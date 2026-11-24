#!/usr/bin/env python
"""Score generated meshes on the Arbor benchmark and print the main-table row per split.

Layout expected: <DIR>/<sample_id>/mesh.ply (as written by scripts/benchmark/generate.py).
A missing mesh counts as an empty object (it is never skipped).

  python scripts/benchmark/score.py --pred manual=outputs/benchmark/manual --pred auto=outputs/benchmark/auto \
      --out outputs/benchmark/scores.json

Geometry terms run on CPU in parallel (--workers). PR renders 4 views per object (nvdiffrast on GPU if
available, otherwise a CPU ray caster; --render-backend) and runs CLIP ViT-L/14 (GPU if available).
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from arbor.benchmark import data, metrics, report, retrieval  # noqa: E402


def _pool(workers: int) -> ProcessPoolExecutor:
    """Spawned (not forked) workers, one raycasting thread each: open3d/torch threads do not survive fork."""
    return ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=_init_worker)


def _init_worker() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    metrics.RAYCAST_THREADS = 1
    try:
        import torch

        torch.set_num_threads(1)
    except Exception:
        pass


def _geometry_job(args):
    split, sample_id, mesh_path = args
    s = {x.id: x for x in data.load_samples(split)}[sample_id]
    t = time.time()
    r = metrics.score_geometry(mesh_path, s)
    r["t_geometry_s"] = round(time.time() - t, 2)
    return r


def _render_job(args):
    mesh_path, out_dir, backend = args
    if mesh_path and Path(mesh_path).is_file():
        mesh = metrics.load_clean_mesh(mesh_path)
    else:
        import open3d as o3d

        mesh = o3d.geometry.TriangleMesh()
    frames = retrieval.render_views(mesh, backend=backend)
    from PIL import Image

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for k, fr in enumerate(frames):
        Image.fromarray(fr, mode="RGBA").save(Path(out_dir) / f"view_{k:02d}.png")
    return str(out_dir)


def _load_views(d: Path):
    import numpy as np
    from PIL import Image

    paths = sorted(d.glob("view_*.png"))
    if len(paths) != len(retrieval.VIEWS):
        raise FileNotFoundError(f"expected {len(retrieval.VIEWS)} views in {d}, found {len(paths)}")
    return [retrieval.grey_on_white(np.asarray(Image.open(p).convert("RGBA"))) for p in paths]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", action="append", required=True, metavar="SPLIT=DIR",
                    help="split name (manual/auto) or split folder, '=', folder of <sample_id>/mesh.ply; repeatable")
    ap.add_argument("--mesh-name", default="mesh.ply")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--render-backend", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--renders-dir", default="", help="where to write the PR views (default: <DIR>/_pr_views)")
    ap.add_argument("--views-from", action="append", default=[], metavar="SPLIT=DIR",
                    help="use existing <DIR>/<sample_id>/view_0[0-3].png instead of rendering (for checks)")
    ap.add_argument("--skip-pr", action="store_true", help="geometry terms only (Ctrl is then not reported)")
    ap.add_argument("--clip-model", default=retrieval.CLIP_MODEL)
    ap.add_argument("--out", default="", help="write summary + per-object rows as JSON")
    a = ap.parse_args()

    preds = [p.split("=", 1) for p in a.pred]
    views_from = dict(v.split("=", 1) for v in a.views_from)
    clip = None
    summaries, per_object = [], {}
    for split, pred_dir in preds:
        samples = data.load_samples(split)
        name = Path(split).name
        mesh_of = {s.id: Path(pred_dir) / s.id / a.mesh_name for s in samples}
        missing = [sid for sid, p in mesh_of.items() if not p.is_file()]
        if missing:
            print(f"[score] {name}: {len(missing)} of {len(samples)} meshes missing, scored as empty: "
                  f"{', '.join(m[:8] for m in missing[:10])}{' ...' if len(missing) > 10 else ''}", flush=True)
        jobs = [(split, s.id, str(mesh_of[s.id]) if mesh_of[s.id].is_file() else None) for s in samples]
        t0 = time.time()
        with _pool(a.workers) as ex:
            rows = list(ex.map(_geometry_job, jobs))
        print(f"[score] {name}: geometry terms for {len(rows)} objects in {time.time() - t0:.0f}s", flush=True)
        by_id = {r["id"]: r for r in rows}

        if not a.skip_pr:
            if name in views_from or split in views_from:
                vroot = Path(views_from.get(name, views_from.get(split)))
                view_dirs = {s.id: vroot / s.id for s in samples}
                print(f"[score] {name}: PR from existing views in {vroot}", flush=True)
            else:
                vroot = Path(a.renders_dir) / name if a.renders_dir else Path(pred_dir) / "_pr_views"
                view_dirs = {s.id: vroot / s.id for s in samples}
                t0 = time.time()
                rjobs = [(str(mesh_of[s.id]) if mesh_of[s.id].is_file() else None, str(view_dirs[s.id]), a.render_backend)
                         for s in samples]
                if a.render_backend == "cuda" or (a.render_backend == "auto" and _cuda_ok()):
                    for j in rjobs:   # one GPU: render in this process
                        _render_job(j)
                else:
                    with _pool(a.workers) as ex:
                        list(ex.map(_render_job, rjobs))
                print(f"[score] {name}: rendered {len(rjobs)} x 4 views in {time.time() - t0:.0f}s -> {vroot}", flush=True)
            clip = clip or retrieval.ClipRetrieval(a.clip_model)
            pr = retrieval.prompt_retrieval([_load_views(view_dirs[s.id]) for s in samples], [s.prompt for s in samples],
                                            [s.prompt for s in samples], clip=clip)
            for s, p in zip(samples, pr):
                by_id[s.id].update(rank_auc=p["rank_auc"], pr=p["pr"], clip_cos=p["cos"])
            summ = report.summarize(rows, split=name)
        else:
            for r in rows:
                r["pr"] = float("nan")
            summ = report.summarize(rows, split=name)
            summ["ctrl"], summ["ctrl_ci95"], summ["pr"] = None, [None, None], None
        summaries.append(summ)
        per_object[name] = rows

    print()
    print(report.markdown_table(summaries))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        report.write_json(a.out, summaries, per_object)
        print(f"\n[score] wrote {a.out}")


def _cuda_ok() -> bool:
    try:
        import torch
        import nvdiffrast.torch  # noqa: F401

        return torch.cuda.is_available()
    except Exception:
        return False


if __name__ == "__main__":
    main()
