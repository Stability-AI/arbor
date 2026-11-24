import argparse
import copy
import importlib
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import open3d as o3d
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from easydict import EasyDict as edict
from PIL import Image, ImageDraw
from tqdm import tqdm


def _parse_instances(instances_arg: Optional[str]) -> Optional[List[str]]:
    if instances_arg is None:
        return None
    if os.path.exists(instances_arg):
        with open(instances_arg, "r") as f:
            return [line.strip() for line in f if line.strip()]
    return [x.strip() for x in instances_arg.split(",") if x.strip()]


def _clean_mesh(mesh: o3d.geometry.TriangleMesh) -> o3d.geometry.TriangleMesh:
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_unreferenced_vertices()
    return mesh


def _subsample_mesh_faces(mesh: o3d.geometry.TriangleMesh, target_faces: int) -> o3d.geometry.TriangleMesh:
    verts = np.asarray(mesh.vertices)
    tris = np.asarray(mesh.triangles)
    if tris.shape[0] <= target_faces:
        return mesh

    idx = np.linspace(0, tris.shape[0] - 1, num=target_faces, dtype=np.int64)
    tris_sub = tris[idx]
    used = np.unique(tris_sub.reshape(-1))
    remap = np.full((verts.shape[0],), -1, dtype=np.int64)
    remap[used] = np.arange(used.shape[0], dtype=np.int64)

    out = o3d.geometry.TriangleMesh()
    out.vertices = o3d.utility.Vector3dVector(verts[used])
    out.triangles = o3d.utility.Vector3iVector(remap[tris_sub])
    return out


def _maybe_simplify_mesh(
    mesh: o3d.geometry.TriangleMesh,
    target_faces: Optional[int],
    method: str = "quadric",
) -> Tuple[o3d.geometry.TriangleMesh, bool, int, int, float]:
    in_faces = int(np.asarray(mesh.triangles).shape[0])
    if target_faces is None or method == "none" or in_faces <= target_faces:
        return mesh, False, in_faces, in_faces, 0.0

    t0 = time.perf_counter()
    simplified = False
    working = o3d.geometry.TriangleMesh(mesh)

    if method == "quadric":
        try:
            working = working.simplify_quadric_decimation(int(target_faces))
            simplified = True
        except Exception:
            simplified = False

    working = _clean_mesh(working)
    out_faces = int(np.asarray(working.triangles).shape[0])

    if out_faces == 0 or out_faces > int(target_faces):
        working = _subsample_mesh_faces(o3d.geometry.TriangleMesh(mesh), int(target_faces))
        working = _clean_mesh(working)
        out_faces = int(np.asarray(working.triangles).shape[0])
        simplified = True

    return working, simplified, in_faces, out_faces, time.perf_counter() - t0


def _load_clean_mesh(path: str) -> o3d.geometry.TriangleMesh:
    mesh = o3d.io.read_triangle_mesh(path)
    return _clean_mesh(mesh)


def _mesh_bounds(mesh: o3d.geometry.TriangleMesh) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    if verts.size == 0:
        zeros = np.zeros(3, dtype=np.float64)
        return zeros, zeros, zeros, zeros
    mins = verts.min(axis=0)
    maxs = verts.max(axis=0)
    center = 0.5 * (mins + maxs)
    extent = maxs - mins
    return mins, maxs, center, extent


def _mesh_surface_area(mesh: o3d.geometry.TriangleMesh) -> float:
    try:
        return float(mesh.get_surface_area())
    except Exception:
        verts = np.asarray(mesh.vertices, dtype=np.float64)
        tris = np.asarray(mesh.triangles, dtype=np.int64)
        if tris.size == 0:
            return 0.0
        v0 = verts[tris[:, 0]]
        v1 = verts[tris[:, 1]]
        v2 = verts[tris[:, 2]]
        return float(0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1).sum())


def _benchmark_mesh_path(path: str, target_faces: Optional[int], method: str, repeats: int) -> float:
    if repeats <= 0:
        return 0.0
    dts: List[float] = []
    for _ in range(max(1, repeats)):
        t0 = time.perf_counter()
        mesh = _load_clean_mesh(path)
        _maybe_simplify_mesh(mesh, target_faces=target_faces, method=method)
        dts.append(time.perf_counter() - t0)
    return float(np.mean(dts))


def _render_snapshot_np(mesh: o3d.geometry.TriangleMesh, resolution: int) -> np.ndarray:
    render_mesh = mesh
    tris_count = int(np.asarray(render_mesh.triangles).shape[0])
    if tris_count > 20000:
        render_mesh, _, _, _, _ = _maybe_simplify_mesh(
            o3d.geometry.TriangleMesh(mesh),
            target_faces=20000,
            method="quadric",
        )

    verts = np.asarray(render_mesh.vertices, dtype=np.float64)
    tris = np.asarray(render_mesh.triangles, dtype=np.int64)
    if verts.size == 0 or tris.size == 0:
        return np.zeros((resolution * 2, resolution * 2, 3), dtype=np.uint8)

    mins = verts.min(axis=0)
    maxs = verts.max(axis=0)
    center = 0.5 * (mins + maxs)
    span = float(np.max(maxs - mins))
    span = max(span, 1e-6)
    verts_n = (verts - center) / span
    faces = verts_n[tris]

    fig = plt.figure(figsize=(4, 4), dpi=resolution / 2)
    fig.patch.set_facecolor((0.05, 0.05, 0.05))
    views = [(20, 35), (20, 125), (20, 215), (70, 35)]
    for i, (elev, azim) in enumerate(views, start=1):
        ax = fig.add_subplot(2, 2, i, projection="3d")
        ax.set_facecolor((0.05, 0.05, 0.05))
        poly = Poly3DCollection(faces, linewidths=0.0)
        poly.set_facecolor((0.72, 0.72, 0.72, 1.0))
        poly.set_edgecolor((0.72, 0.72, 0.72, 1.0))
        ax.add_collection3d(poly)
        ax.set_xlim(-0.55, 0.55)
        ax.set_ylim(-0.55, 0.55)
        ax.set_zlim(-0.55, 0.55)
        ax.view_init(elev=elev, azim=azim)
        ax.set_axis_off()
        ax.set_box_aspect((1, 1, 1))

    fig.subplots_adjust(0, 0, 1, 1, 0.01, 0.01)
    fig.canvas.draw()
    image = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)[..., :3].copy()
    plt.close(fig)
    return image


def _draw_text_block(draw: ImageDraw.ImageDraw, xy: Tuple[int, int], lines: Sequence[str], fill=(245, 245, 245)) -> None:
    x, y = xy
    for line in lines:
        draw.text((x, y), line, fill=fill)
        y += 16


def _make_overview(
    rows: Sequence[Dict[str, object]],
    out_path: str,
    resolution: int,
) -> None:
    if len(rows) == 0:
        return

    cell_w = resolution * 2 + 32
    cell_h = resolution * 2 + 132
    cols = 2
    header_h = 42
    canvas = Image.new("RGB", (cols * cell_w, header_h + len(rows) * cell_h), (12, 12, 12))
    draw = ImageDraw.Draw(canvas)

    headers = ["GT Mesh", "Reduced Mesh"]
    for c, title in enumerate(headers):
        draw.rectangle([c * cell_w, 0, (c + 1) * cell_w, header_h], fill=(22, 22, 22))
        draw.text((12 + c * cell_w, 12), title, fill=(240, 240, 240))

    for r, row in enumerate(rows):
        y0 = header_h + r * cell_h
        gt_img = Image.fromarray(row["gt_image"])
        rd_img = Image.fromarray(row["reduced_image"])
        canvas.paste(gt_img, (16, y0 + 44))
        canvas.paste(rd_img, (cell_w + 16, y0 + 44))

        common_lines = [
            f'{row["instance"]}',
            f'faces {row["faces_in"]} -> {row["faces_out"]} ({row["face_reduction_pct"]:.1f}% cut)',
            f'bytes {row["bytes_in_mb"]:.2f}MB -> {row["bytes_out_mb"]:.2f}MB',
            f'path speed {row["online_ms"]:.1f}ms -> {row["reduced_ms"]:.1f}ms ({row["speedup_x"]:.2f}x)',
        ]
        drift_lines = [
            f'center drift {row["center_rel"]:.5f}',
            f'extent err {row["extent_rel"]:.5f}',
            f'area err {row["area_rel"]:.5f}',
        ]
        seg_line = row.get("segmented_line")

        _draw_text_block(draw, (16, y0 + 8), common_lines + drift_lines + ([seg_line] if seg_line else []))
        _draw_text_block(draw, (cell_w + 16, y0 + 8), drift_lines + ([seg_line] if seg_line else []))

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    canvas.save(out_path)


def _select_instances(output_dir: str, metadata: Optional[pd.DataFrame], instances_arg: Optional[str], rank: int, world_size: int) -> List[str]:
    instances = _parse_instances(instances_arg)
    if instances is not None:
        return instances

    if metadata is not None:
        if "rendered" in metadata.columns:
            metadata = metadata[metadata["rendered"] == True]
        instances = metadata["sha256"].astype(str).tolist()
    else:
        renders_root = os.path.join(output_dir, "renders")
        instances = [
            d for d in sorted(os.listdir(renders_root))
            if os.path.exists(os.path.join(renders_root, d, "mesh.ply"))
        ]

    start = len(instances) * rank // world_size
    end = len(instances) * (rank + 1) // world_size
    return instances[start:end]


def _load_metadata(output_dir: str) -> Optional[pd.DataFrame]:
    metadata_path = os.path.join(output_dir, "metadata.csv")
    if not os.path.exists(metadata_path):
        return None
    return pd.read_csv(metadata_path)


def _process_instance(instance: str, opt: edict, metadata_row: Optional[pd.Series]) -> Optional[Dict[str, object]]:
    mesh_path = os.path.join(opt.output_dir, "renders", instance, "mesh.ply")
    if not os.path.exists(mesh_path):
        return None

    simplified_path = os.path.join(opt.output_dir, "renders", instance, opt.simplified_filename)
    mesh = _load_clean_mesh(mesh_path)
    if len(mesh.triangles) == 0:
        return None

    simplified_mesh, simplified, faces_in, faces_out, simplify_s = _maybe_simplify_mesh(
        mesh,
        target_faces=opt.max_faces,
        method=opt.method,
    )

    mins_in, maxs_in, center_in, extent_in = _mesh_bounds(mesh)
    mins_out, maxs_out, center_out, extent_out = _mesh_bounds(simplified_mesh)
    scale = max(float(np.linalg.norm(extent_in)), 1e-12)
    center_rel = float(np.linalg.norm(center_out - center_in) / scale)
    extent_rel = float(np.max(np.abs(extent_out - extent_in)) / max(float(np.max(np.abs(extent_in))), 1e-12))
    area_in = _mesh_surface_area(mesh)
    area_out = _mesh_surface_area(simplified_mesh)
    area_rel = float(abs(area_out - area_in) / max(area_in, 1e-12))

    rejected = (
        faces_out <= 0
        or center_rel > opt.max_center_rel_error
        or extent_rel > opt.max_extent_rel_error
    )

    wrote = False
    reason = "already_under_target"
    if simplified and not rejected:
        os.makedirs(os.path.dirname(simplified_path), exist_ok=True)
        if opt.overwrite or not os.path.exists(simplified_path):
            o3d.io.write_triangle_mesh(simplified_path, simplified_mesh)
        wrote = os.path.exists(simplified_path)
        reason = "simplified"
    elif rejected:
        reason = "rejected_quality_guard"
    elif opt.write_below_threshold:
        if opt.overwrite or not os.path.exists(simplified_path):
            o3d.io.write_triangle_mesh(simplified_path, mesh)
        wrote = os.path.exists(simplified_path)
        reason = "copied_below_threshold"

    source_bytes = os.path.getsize(mesh_path)
    reduced_bytes = os.path.getsize(simplified_path) if os.path.exists(simplified_path) else source_bytes
    reduced_bench_path = simplified_path if os.path.exists(simplified_path) else mesh_path
    if opt.benchmark_repeats > 0:
        online_s = _benchmark_mesh_path(mesh_path, target_faces=opt.max_faces, method=opt.method, repeats=opt.benchmark_repeats)
        reduced_s = _benchmark_mesh_path(reduced_bench_path, target_faces=opt.max_faces, method=opt.method, repeats=opt.benchmark_repeats)
        speedup_est = float(online_s / max(reduced_s, 1e-9))
    else:
        online_s = 0.0
        reduced_s = 0.0
        speedup_est = float(max(faces_in, 1) / max(faces_out, 1))

    segmented_line = None
    segmented_path = None
    if metadata_row is not None and isinstance(metadata_row.get("segmented_path"), str) and metadata_row.get("segmented_path"):
        segmented_path = metadata_row.get("segmented_path")
    else:
        guess = os.path.join(opt.output_dir, "segments", f"{instance}.ply")
        if os.path.exists(guess):
            segmented_path = os.path.join("segments", f"{instance}.ply")
    if segmented_path:
        seg_abs = segmented_path if os.path.isabs(segmented_path) else os.path.join(opt.output_dir, segmented_path)
        if os.path.exists(seg_abs):
            seg_mesh = _load_clean_mesh(seg_abs)
            seg_faces = int(np.asarray(seg_mesh.triangles).shape[0])
            segmented_line = f"PartSAM unchanged: {seg_faces} faces"

    return {
        "sha256": instance,
        "mesh_simplified_available": bool(wrote),
        "mesh_simplified_path": os.path.join("renders", instance, opt.simplified_filename) if wrote else None,
        "mesh_simplified_face_count": int(faces_out),
        "mesh_simplified_face_ratio": float(faces_out) / max(1, int(faces_in)),
        "mesh_simplified_size_bytes": int(reduced_bytes if wrote else 0),
        "mesh_simplified_speedup_est": speedup_est,
        "mesh_simplified_reason": reason,
        "mesh_simplified_center_rel_error": center_rel,
        "mesh_simplified_extent_rel_error": extent_rel,
        "mesh_simplified_area_rel_error": area_rel,
        "source_face_count": int(faces_in),
        "source_size_bytes": int(source_bytes),
        "simplify_runtime_s": float(simplify_s),
        "online_est_s": float(online_s),
        "precomputed_est_s": float(reduced_s),
        "source_mesh_path": mesh_path,
        "reduced_mesh_path": simplified_path if os.path.exists(simplified_path) else mesh_path,
        "segmented_line": segmented_line,
    }


def _write_records(records: List[Dict[str, object]], output_dir: str, rank: int) -> str:
    df = pd.DataFrame.from_records([
        {
            k: v
            for k, v in row.items()
            if k not in {"segmented_line"}
        }
        for row in records
    ])
    out_path = os.path.join(output_dir, f"mesh_reduced_{rank}.csv")
    df.to_csv(out_path, index=False)
    return out_path


def _render_report(records: List[Dict[str, object]], report_dir: str, num_visualize: int, resolution: int) -> Optional[str]:
    if num_visualize <= 0 or len(records) == 0:
        return None

    rows = []
    ranked = sorted(records, key=lambda row: (row["mesh_simplified_speedup_est"], row["source_face_count"]), reverse=True)
    for row in ranked[:num_visualize]:
        gt_img = _render_snapshot_np(_load_clean_mesh(row["source_mesh_path"]), resolution=resolution)
        reduced_img = _render_snapshot_np(_load_clean_mesh(row["reduced_mesh_path"]), resolution=resolution)
        rows.append(
            {
                "instance": row["sha256"],
                "gt_image": gt_img,
                "reduced_image": reduced_img,
                "faces_in": row["source_face_count"],
                "faces_out": row["mesh_simplified_face_count"],
                "face_reduction_pct": 100.0 * (1.0 - float(row["mesh_simplified_face_ratio"])),
                "bytes_in_mb": float(row["source_size_bytes"]) / (1024.0 * 1024.0),
                "bytes_out_mb": float(row["mesh_simplified_size_bytes"] or row["source_size_bytes"]) / (1024.0 * 1024.0),
                "online_ms": 1000.0 * float(row["online_est_s"]),
                "reduced_ms": 1000.0 * float(row["precomputed_est_s"]),
                "speedup_x": float(row["mesh_simplified_speedup_est"]),
                "center_rel": float(row["mesh_simplified_center_rel_error"]),
                "extent_rel": float(row["mesh_simplified_extent_rel_error"]),
                "area_rel": float(row["mesh_simplified_area_rel_error"]),
                "segmented_line": row.get("segmented_line"),
            }
        )

    os.makedirs(report_dir, exist_ok=True)
    out_path = os.path.join(report_dir, "mesh_reduction_overview.png")
    _make_overview(rows, out_path, resolution=resolution)
    return out_path


if __name__ == "__main__":
    dataset_name = None
    if len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
        dataset_name = sys.argv[1]
        dataset_utils = importlib.import_module(f"datasets.{dataset_name}")
    else:
        dataset_utils = None

    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str, required=True, help="Dataset or render-root directory")
    parser.add_argument("--instances", type=str, default=None, help="Comma-separated ids or path to a text file")
    parser.add_argument("--max_faces", type=int, default=50000, help="Target maximum face count")
    parser.add_argument("--method", type=str, default="quadric", choices=["quadric", "none"])
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip_existing", action="store_true", help="Skip instances that already have the simplified mesh file")
    parser.add_argument("--write_below_threshold", action="store_true", help="Also write mesh_simplified.ply for meshes already under the target")
    parser.add_argument("--simplified_filename", type=str, default="mesh_simplified.ply")
    parser.add_argument("--benchmark_repeats", type=int, default=3)
    parser.add_argument("--max_workers", type=int, default=max(1, os.cpu_count() or 1))
    parser.add_argument("--report_dir", type=str, default=None)
    parser.add_argument("--num_visualize", type=int, default=8)
    parser.add_argument("--resolution", type=int, default=192)
    parser.add_argument("--progress_log_every", type=int, default=100)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world_size", type=int, default=1)
    parser.add_argument("--max_center_rel_error", type=float, default=0.01)
    parser.add_argument("--max_extent_rel_error", type=float, default=0.02)
    if dataset_utils is not None:
        dataset_utils.add_args(parser)

    argv = sys.argv[2:] if dataset_name is not None else sys.argv[1:]
    opt = edict(vars(parser.parse_args(argv)))

    metadata = _load_metadata(opt.output_dir)
    metadata_by_sha: Dict[str, pd.Series] = {}
    if metadata is not None and "sha256" in metadata.columns:
        metadata_by_sha = {str(row["sha256"]): row for _, row in metadata.iterrows()}

    instances = _select_instances(opt.output_dir, metadata, opt.instances, opt.rank, opt.world_size)
    if opt.skip_existing and not opt.overwrite:
        instances = [
            instance for instance in instances
            if not os.path.exists(os.path.join(opt.output_dir, "renders", instance, opt.simplified_filename))
        ]
    print(f"Processing {len(instances)} instances from {opt.output_dir}")

    records: List[Dict[str, object]] = []

    def _worker(instance: str) -> Optional[Dict[str, object]]:
        return _process_instance(instance, opt, metadata_by_sha.get(instance))

    t_start = time.perf_counter()
    completed = 0
    with ThreadPoolExecutor(max_workers=opt.max_workers) as executor, tqdm(total=len(instances), desc="Reducing meshes", dynamic_ncols=True, mininterval=1.0) as pbar:
        futures = [executor.submit(_worker, instance) for instance in instances]
        for future in as_completed(futures):
            record = future.result()
            if record is not None:
                records.append(record)
            completed += 1
            pbar.update()
            if opt.progress_log_every > 0 and (completed == len(instances) or completed % opt.progress_log_every == 0):
                elapsed = time.perf_counter() - t_start
                rate = completed / max(elapsed, 1e-9)
                remaining = len(instances) - completed
                eta_s = remaining / max(rate, 1e-9)
                eta_m = eta_s / 60.0
                print(
                    f"[progress] {completed}/{len(instances)} done | "
                    f"elapsed={elapsed/60.0:.1f}m | rate={rate:.2f} obj/s | eta={eta_m:.1f}m",
                    flush=True,
                )

    csv_path = _write_records(records, opt.output_dir, opt.rank)
    print(f"Wrote records to {csv_path}")

    if opt.report_dir:
        report_path = _render_report(records, opt.report_dir, opt.num_visualize, opt.resolution)
        if report_path is not None:
            print(f"Wrote overview to {report_path}")
