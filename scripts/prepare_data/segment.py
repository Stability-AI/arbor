import os
import sys
import copy
import shutil
import importlib
import argparse
import subprocess
import tempfile
import time
from collections import Counter
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import trimesh
from easydict import EasyDict as edict
from tqdm import tqdm


def _parse_instances(instances_arg: str) -> List[str]:
    if os.path.exists(instances_arg):
        with open(instances_arg, "r") as f:
            return [line.strip() for line in f if line.strip()]
    return [x.strip() for x in instances_arg.split(",") if x.strip()]


def _chunks(items: List[str], chunk_size: int) -> List[List[str]]:
    if len(items) == 0:
        return []
    if chunk_size <= 0 or chunk_size >= len(items):
        return [items]
    return [items[i : i + chunk_size] for i in range(0, len(items), chunk_size)]


def _resolve_python_executable(executable: str) -> str:
    if os.path.exists(executable):
        return os.path.abspath(executable)
    resolved = shutil.which(executable)
    if resolved is None:
        raise ValueError(f"PartSAM python not found: {executable}")
    return resolved


def _copy_or_symlink(src: str, dst: str, copy_inputs: bool) -> None:
    if copy_inputs:
        shutil.copy2(src, dst)
    else:
        os.symlink(src, dst)


def _maybe_simplify_mesh_for_partsam(
    src_mesh_path: str,
    dst_mesh_path: str,
    max_faces: int,
) -> bool:
    """Write a simplified mesh for PartSAM. Returns True when simplified output is written."""
    if max_faces <= 0:
        return False

    mesh = _load_trimesh(src_mesh_path)
    if len(mesh.faces) <= max_faces:
        return False

    simplified = None
    simplify_error = None

    # Try trimesh path first (requires fast_simplification).
    try:
        simplified = mesh.simplify_quadric_decimation(max_faces)
    except Exception as e:
        simplify_error = e

    # Fallback to Open3D decimation if trimesh backend is unavailable.
    if simplified is None or len(simplified.faces) == 0:
        try:
            import open3d as o3d
            o3m = o3d.io.read_triangle_mesh(src_mesh_path)
            if len(o3m.triangles) > 0:
                o3m = o3m.simplify_quadric_decimation(target_number_of_triangles=max_faces)
                if len(o3m.triangles) > 0:
                    simplified = trimesh.Trimesh(
                        vertices=np.asarray(o3m.vertices),
                        faces=np.asarray(o3m.triangles),
                        process=False,
                    )
        except Exception as e:
            if simplify_error is None:
                simplify_error = e

    if simplified is None or len(simplified.faces) == 0:
        print(
            f"[PartSAM] WARN: simplify failed for {os.path.basename(src_mesh_path)}: "
            f"{simplify_error}"
        )
        return False

    simplified.export(dst_mesh_path)
    print(
        f"[PartSAM] Simplified {os.path.basename(src_mesh_path)} faces "
        f"{len(mesh.faces)} -> {len(simplified.faces)}"
    )
    return True


def _cache_simplified_mesh_path(simplified_cache_dir: str, sha256: str, max_faces: int) -> str:
    return os.path.join(simplified_cache_dir, f"{sha256}_f{int(max_faces)}.ply")


def _load_mesh_face_count(path: str) -> int:
    try:
        mesh = _load_trimesh(path)
        return int(len(mesh.faces))
    except Exception:
        return 0


def _estimate_partsam_input_faces(
    sha256: str,
    opt: edict,
    *,
    max_input_faces: int,
    simplified_cache_dir: Optional[str],
    face_count_cache: Dict[str, int],
) -> int:
    if sha256 in face_count_cache:
        return face_count_cache[sha256]

    src = os.path.join(opt.output_dir, "renders", sha256, "mesh.ply")
    estimated = _load_mesh_face_count(src)
    if max_input_faces > 0:
        cached = None
        if simplified_cache_dir is not None:
            cached = _cache_simplified_mesh_path(simplified_cache_dir, sha256, max_input_faces)
        if cached is not None and os.path.exists(cached):
            estimated = _load_mesh_face_count(cached)
        elif estimated > 0:
            estimated = min(int(estimated), int(max_input_faces))

    face_count_cache[sha256] = int(estimated)
    return int(estimated)


def _build_face_budget_chunks(
    items: List[str],
    *,
    chunk_size: int,
    face_budget: int,
    face_lookup: Dict[str, int],
) -> List[List[str]]:
    if len(items) == 0:
        return []
    if int(face_budget) <= 0:
        return _chunks(items, chunk_size)

    max_items = int(chunk_size) if int(chunk_size) > 0 else None
    budget = max(1, int(face_budget))
    ordered = sorted(items, key=lambda sha: (-int(face_lookup.get(sha, 0)), sha))

    chunk_list: List[List[str]] = []
    current: List[str] = []
    current_faces = 0

    for sha256 in ordered:
        est_faces = max(1, int(face_lookup.get(sha256, 0)))
        should_flush = (
            len(current) > 0
            and (
                (max_items is not None and len(current) >= max_items)
                or (current_faces + est_faces > budget)
            )
        )
        if should_flush:
            chunk_list.append(current)
            current = []
            current_faces = 0

        current.append(sha256)
        current_faces += est_faces

        if max_items is not None and len(current) >= max_items:
            chunk_list.append(current)
            current = []
            current_faces = 0

    if len(current) > 0:
        chunk_list.append(current)

    return chunk_list


def _stage_chunk_inputs(
    chunk_sha256: List[str],
    output_dir: str,
    copy_inputs: bool,
    tmp_root: str,
    max_input_faces: int,
    simplified_cache_dir: Optional[str] = None,
) -> str:
    chunk_input_dir = tempfile.mkdtemp(prefix="partsam_inputs_", dir=tmp_root)
    if simplified_cache_dir is not None:
        os.makedirs(simplified_cache_dir, exist_ok=True)

    for sha256 in chunk_sha256:
        src = os.path.join(output_dir, "renders", sha256, "mesh.ply")
        dst = os.path.join(chunk_input_dir, f"{sha256}.ply")

        # Reuse cached simplification across retries/chunks.
        if max_input_faces > 0 and simplified_cache_dir is not None:
            cached = _cache_simplified_mesh_path(simplified_cache_dir, sha256, max_input_faces)
            if os.path.exists(cached):
                _copy_or_symlink(cached, dst, copy_inputs=copy_inputs)
                continue
            if _maybe_simplify_mesh_for_partsam(src, cached, max_faces=max_input_faces):
                _copy_or_symlink(cached, dst, copy_inputs=copy_inputs)
                continue

        _copy_or_symlink(src, dst, copy_inputs=copy_inputs)

    return chunk_input_dir


def _load_trimesh(path: str) -> trimesh.Trimesh:
    mesh = trimesh.load(path, force="mesh", process=False)
    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.dump(concatenate=True)
    return mesh


def _partsam_norm_center_scale(vertices: np.ndarray) -> Tuple[np.ndarray, float]:
    bbmin = vertices.min(axis=0)
    bbmax = vertices.max(axis=0)
    center = (bbmin + bbmax) * 0.5
    extent = float((bbmax - bbmin).max())
    if extent <= 1e-12:
        return center, 1.0
    scale = 2.0 * 0.9 / extent
    return center, scale


def _restore_partsam_output_to_source_space(partsam_mesh_path: str, source_mesh_path: str) -> None:
    """PartSAM exports in normalized space. Map output back to source mesh space."""
    src = _load_trimesh(source_mesh_path)
    out = _load_trimesh(partsam_mesh_path)

    src_vertices = np.asarray(src.vertices, dtype=np.float64)
    center, scale = _partsam_norm_center_scale(src_vertices)

    out_vertices = np.asarray(out.vertices, dtype=np.float64)
    out.vertices = (out_vertices / scale) + center
    out.export(partsam_mesh_path)


def _clear_chunk_stale_outputs(chunk_sha256: List[str], results_dir: str) -> None:
    for sha256 in chunk_sha256:
        stale = os.path.join(results_dir, f"{sha256}.ply")
        if os.path.exists(stale):
            os.remove(stale)


def _build_partsam_cmd(
    chunk_input_dir: str,
    opt: edict,
    extra_overrides: Optional[List[str]] = None,
) -> List[str]:
    runner_script = os.path.join(os.path.dirname(__file__), "partsam_eval.py")
    graph_cut = "false"
    overrides = list(opt.partsam_overrides)
    if extra_overrides:
        overrides.extend(extra_overrides)

    filtered_overrides = []
    for override in overrides:
        if override.startswith("eval_params.use_graph_cut="):
            graph_cut = override.split("=", 1)[1].strip().lower()
        else:
            filtered_overrides.append(override)

    cmd = [
        opt.partsam_python,
        "-u",
        runner_script,
        "--partsam_repo",
        opt.partsam_repo,
        "--config",
        opt.partsam_config,
        "--config_dir",
        opt.partsam_config_dir,
        "--root_dir",
        chunk_input_dir,
        "--ckpt_path",
        opt.partsam_ckpt_path,
        "--results_dir",
        os.path.join(opt.partsam_repo, "results"),
        "--use_graph_cut",
        graph_cut,
        "--graph_cut_backend",
        opt.partsam_graph_cut_backend,
        "--post_workers",
        str(int(opt.partsam_post_workers)),
    ]
    for override in filtered_overrides:
        cmd.extend(["--override", override])
    return cmd


def _run_partsam_command(
    chunk_sha256: List[str],
    opt: edict,
    tmp_root: str,
    logs_dir: str,
    label: str,
    *,
    max_input_faces: int,
    extra_overrides: Optional[List[str]],
    timeout_sec: int,
    simplified_cache_dir: Optional[str],
) -> Tuple[int, str, Dict[str, float]]:
    os.makedirs(logs_dir, exist_ok=True)
    log_path = os.path.join(logs_dir, f"{label}.log")

    stage_input_t0 = time.perf_counter()
    chunk_input_dir = _stage_chunk_inputs(
        chunk_sha256=chunk_sha256,
        output_dir=opt.output_dir,
        copy_inputs=opt.copy_inputs,
        tmp_root=tmp_root,
        max_input_faces=int(max_input_faces),
        simplified_cache_dir=simplified_cache_dir,
    )
    stage_input_s = time.perf_counter() - stage_input_t0

    cmd = _build_partsam_cmd(chunk_input_dir, opt, extra_overrides=extra_overrides)
    env = os.environ.copy()
    if opt.partsam_cuda_alloc_conf:
        env["PYTORCH_CUDA_ALLOC_CONF"] = opt.partsam_cuda_alloc_conf

    timeout_sec = int(timeout_sec) if int(timeout_sec) > 0 else None
    return_code = -1
    stage_exec_t0 = time.perf_counter()

    with open(log_path, "w") as logf:
        logf.write("[PartSAM] Command:\n")
        logf.write(" ".join(cmd) + "\n\n")
        logf.write(f"[PartSAM] Chunk size: {len(chunk_sha256)}\n")
        if timeout_sec is not None:
            logf.write(f"[PartSAM] TimeoutSec: {timeout_sec}\n")
        if opt.partsam_cuda_alloc_conf:
            logf.write(f"[PartSAM] PYTORCH_CUDA_ALLOC_CONF={opt.partsam_cuda_alloc_conf}\n")
        logf.flush()

        try:
            proc = subprocess.run(
                cmd,
                cwd=opt.partsam_repo,
                stdout=logf,
                stderr=subprocess.STDOUT,
                env=env,
                timeout=timeout_sec,
            )
            return_code = int(proc.returncode)
        except subprocess.TimeoutExpired:
            logf.write("\n[PartSAM] TIMEOUT\n")
            return_code = 124
        except Exception as e:
            logf.write(f"\n[PartSAM] EXECUTION ERROR: {e}\n")
            return_code = 125

    stage_exec_s = time.perf_counter() - stage_exec_t0
    shutil.rmtree(chunk_input_dir, ignore_errors=True)
    return return_code, log_path, {
        "segment_stage_input_s": float(stage_input_s),
        "segment_stage_exec_s": float(stage_exec_s),
    }


def _detect_failure_reason(return_code: int, log_path: str) -> str:
    try:
        with open(log_path, "r", errors="ignore") as f:
            txt = f.read().lower()
    except Exception:
        txt = ""

    if int(return_code) == 124:
        return "timeout"
    if "outofmemoryerror" in txt or "cuda out of memory" in txt:
        return "oom"
    if any(line.strip() == "[partsam] timeout" for line in txt.splitlines()):
        return "timeout"
    if "invalid index of a 0-dim tensor" in txt:
        return "partsam_scalar_index"
    if return_code == 0:
        if '"event": "mesh_error"' in txt or '"event": "async_mesh_error"' in txt:
            return "mesh_error"
        return "none"
    return f"exit_{return_code}"


def _is_non_retryable_failure_reason(failure_reason: str) -> bool:
    return failure_reason in {"partsam_scalar_index"}


def _segment_quality_stats(segmented_mesh_path: str) -> Tuple[int, float]:
    mesh = _load_trimesh(segmented_mesh_path)
    if not hasattr(mesh, "visual") or mesh.visual is None:
        return 0, 1.0
    face_colors = getattr(mesh.visual, "face_colors", None)
    if face_colors is None:
        return 0, 1.0
    face_colors = np.asarray(face_colors)
    if face_colors.ndim != 2 or face_colors.shape[0] == 0:
        return 0, 1.0
    if face_colors.shape[1] >= 3:
        labels = face_colors[:, :3].astype(np.uint8)
    else:
        labels = face_colors.astype(np.uint8)
    _, counts = np.unique(labels, axis=0, return_counts=True)
    if counts.size == 0:
        return 0, 1.0
    dominant_frac = float(counts.max() / max(int(counts.sum()), 1))
    return int(counts.size), dominant_frac


def _fails_quality_gate(num_labels: int, dominant_frac: float, opt: edict) -> bool:
    return (
        num_labels < int(opt.partsam_quality_min_labels)
        or dominant_frac > float(opt.partsam_quality_max_dominant_frac)
    )


def _collect_chunk_records(
    chunk_sha256: List[str],
    opt: edict,
    results_dir: str,
    failure_reason: str,
    log_path: str,
    quality_gate_enabled: bool,
    *,
    return_code: int,
    chunk_size: int,
    retry_depth: int,
    chunk_est_input_faces: Optional[int],
    chunk_metrics: Optional[Dict[str, float]],
) -> Dict[str, Dict]:
    collect_t0 = time.perf_counter()
    segments_dir = os.path.join(opt.output_dir, "segments")
    os.makedirs(segments_dir, exist_ok=True)
    rel_log_path = os.path.relpath(log_path, opt.output_dir) if log_path.startswith(opt.output_dir) else log_path

    records: Dict[str, Dict] = {}
    for sha256 in chunk_sha256:
        partsam_result = os.path.join(results_dir, f"{sha256}.ply")
        target_rel = os.path.join("segments", f"{sha256}.ply")
        target_abs = os.path.join(opt.output_dir, target_rel)
        source_mesh = os.path.join(opt.output_dir, "renders", sha256, "mesh.ply")

        if os.path.exists(partsam_result):
            try:
                shutil.copy2(partsam_result, target_abs)
                _restore_partsam_output_to_source_space(target_abs, source_mesh)
                num_labels, dominant_frac = _segment_quality_stats(target_abs)
                if quality_gate_enabled and _fails_quality_gate(num_labels, dominant_frac, opt):
                    if os.path.exists(target_abs):
                        os.remove(target_abs)
                    records[sha256] = {
                        "sha256": sha256,
                        "segmented": False,
                        "segmented_path": None,
                        "segment_error": "quality_gate",
                        "segment_log": rel_log_path,
                        "segment_num_labels": num_labels,
                        "segment_dominant_frac": dominant_frac,
                    }
                else:
                    records[sha256] = {
                        "sha256": sha256,
                        "segmented": True,
                        "segmented_path": target_rel,
                        "segment_error": None,
                        "segment_log": rel_log_path,
                        "segment_num_labels": num_labels,
                        "segment_dominant_frac": dominant_frac,
                    }
            except Exception as e:
                if os.path.exists(target_abs):
                    os.remove(target_abs)
                records[sha256] = {
                    "sha256": sha256,
                    "segmented": False,
                    "segmented_path": None,
                    "segment_error": f"restore_failed:{e}",
                    "segment_log": rel_log_path,
                    "segment_num_labels": None,
                    "segment_dominant_frac": None,
                }
        else:
            miss_reason = "missing_result" if failure_reason == "none" else failure_reason
            records[sha256] = {
                "sha256": sha256,
                "segmented": False,
                "segmented_path": None,
                "segment_error": miss_reason,
                "segment_log": rel_log_path,
                "segment_num_labels": None,
                "segment_dominant_frac": None,
            }

    if not opt.keep_partsam_results:
        for sha256 in chunk_sha256:
            partsam_result = os.path.join(results_dir, f"{sha256}.ply")
            if os.path.exists(partsam_result):
                os.remove(partsam_result)

    collect_s = time.perf_counter() - collect_t0
    input_s = float((chunk_metrics or {}).get("segment_stage_input_s", 0.0))
    exec_s = float((chunk_metrics or {}).get("segment_stage_exec_s", 0.0))
    common = {
        "segment_return_code": int(return_code),
        "segment_retry_depth": int(retry_depth),
        "segment_chunk_size": int(chunk_size),
        "segment_chunk_est_input_faces": None if chunk_est_input_faces is None else int(chunk_est_input_faces),
        "segment_stage_input_s": input_s,
        "segment_stage_exec_s": exec_s,
        "segment_stage_collect_s": float(collect_s),
        "segment_stage_total_s": float(input_s + exec_s + collect_s),
    }
    for rec in records.values():
        rec.update(common)

    return records


def _split_list(items: List[str]) -> Tuple[List[str], List[str]]:
    mid = len(items) // 2
    if mid <= 0:
        return items, []
    return items[:mid], items[mid:]


def _process_chunk_recursive(
    chunk_sha256: List[str],
    opt: edict,
    tmp_root: str,
    logs_dir: str,
    results_dir: str,
    label: str,
    *,
    max_input_faces: int,
    extra_overrides: Optional[List[str]],
    timeout_sec: int,
    quality_gate_enabled: bool,
    retry_failed_chunks: bool,
    depth: int = 0,
    simplified_cache_dir: Optional[str] = None,
    face_lookup: Optional[Dict[str, int]] = None,
) -> List[Dict]:
    if len(chunk_sha256) == 0:
        return []

    chunk_est_input_faces = None
    if face_lookup is not None:
        chunk_est_input_faces = int(sum(int(face_lookup.get(sha, 0)) for sha in chunk_sha256))

    _clear_chunk_stale_outputs(chunk_sha256, results_dir)
    return_code, log_path, chunk_metrics = _run_partsam_command(
        chunk_sha256=chunk_sha256,
        opt=opt,
        tmp_root=tmp_root,
        logs_dir=logs_dir,
        label=label,
        max_input_faces=max_input_faces,
        extra_overrides=extra_overrides,
        timeout_sec=timeout_sec,
        simplified_cache_dir=simplified_cache_dir,
    )
    failure_reason = _detect_failure_reason(return_code, log_path)
    records_map = _collect_chunk_records(
        chunk_sha256=chunk_sha256,
        opt=opt,
        results_dir=results_dir,
        failure_reason=failure_reason,
        log_path=log_path,
        quality_gate_enabled=quality_gate_enabled,
        return_code=return_code,
        chunk_size=len(chunk_sha256),
        retry_depth=depth,
        chunk_est_input_faces=chunk_est_input_faces,
        chunk_metrics=chunk_metrics,
    )

    if return_code == 0 and all(records_map[sha]["segmented"] for sha in chunk_sha256):
        return [records_map[sha] for sha in chunk_sha256]

    unresolved = [sha for sha in chunk_sha256 if not records_map[sha]["segmented"]]
    if len(unresolved) == 0:
        return [records_map[sha] for sha in chunk_sha256]

    if not retry_failed_chunks:
        return [records_map[sha] for sha in chunk_sha256]

    if _is_non_retryable_failure_reason(failure_reason):
        print(
            f"[PartSAM] chunk {label} hit non-retryable failure ({failure_reason}); "
            f"keeping {len(unresolved)} unresolved without split"
        )
        return [records_map[sha] for sha in chunk_sha256]

    if len(unresolved) <= 1 or depth >= int(opt.max_split_depth):
        return [records_map[sha] for sha in chunk_sha256]

    left, right = _split_list(unresolved)
    if len(right) == 0:
        return [records_map[sha] for sha in chunk_sha256]

    print(
        f"[PartSAM] chunk {label} failed ({failure_reason}); splitting unresolved "
        f"{len(unresolved)} -> {len(left)} + {len(right)}"
    )

    merged = {sha: records_map[sha] for sha in chunk_sha256 if records_map[sha]["segmented"]}

    left_records = _process_chunk_recursive(
        left,
        opt=opt,
        tmp_root=tmp_root,
        logs_dir=logs_dir,
        results_dir=results_dir,
        label=f"{label}_L",
        max_input_faces=max_input_faces,
        extra_overrides=extra_overrides,
        timeout_sec=timeout_sec,
        quality_gate_enabled=quality_gate_enabled,
        retry_failed_chunks=retry_failed_chunks,
        depth=depth + 1,
        simplified_cache_dir=simplified_cache_dir,
        face_lookup=face_lookup,
    )
    right_records = _process_chunk_recursive(
        right,
        opt=opt,
        tmp_root=tmp_root,
        logs_dir=logs_dir,
        results_dir=results_dir,
        label=f"{label}_R",
        max_input_faces=max_input_faces,
        extra_overrides=extra_overrides,
        timeout_sec=timeout_sec,
        quality_gate_enabled=quality_gate_enabled,
        retry_failed_chunks=retry_failed_chunks,
        depth=depth + 1,
        simplified_cache_dir=simplified_cache_dir,
        face_lookup=face_lookup,
    )

    for rec in left_records + right_records:
        merged[rec["sha256"]] = rec

    return [merged[sha] for sha in chunk_sha256]


def _write_records(records: List[Dict], output_path: str) -> None:
    cols = [
        "sha256",
        "segmented",
        "segmented_path",
        "segment_error",
        "segment_log",
        "segment_num_labels",
        "segment_dominant_frac",
        "segment_return_code",
        "segment_retry_depth",
        "segment_chunk_size",
        "segment_chunk_est_input_faces",
        "segment_stage_input_s",
        "segment_stage_exec_s",
        "segment_stage_collect_s",
        "segment_stage_total_s",
    ]
    incoming = pd.DataFrame.from_records(records)
    if len(incoming) == 0:
        incoming = pd.DataFrame(columns=cols)

    if os.path.exists(output_path):
        try:
            existing = pd.read_csv(output_path)
        except Exception:
            existing = pd.DataFrame(columns=cols)
    else:
        existing = pd.DataFrame(columns=cols)

    for c in cols:
        if c not in existing.columns:
            existing[c] = None
        if c not in incoming.columns:
            incoming[c] = None

    merged = pd.concat([existing[cols], incoming[cols]], axis=0)
    if len(merged) > 0:
        merged = merged.drop_duplicates(subset=["sha256"], keep="last")
        merged = merged.sort_values("sha256")
    merged.to_csv(output_path, index=False)


def _print_progress(prefix: str, processed: int, total: int, succeeded: int, failed: int) -> None:
    pct = 100.0 * processed / max(total, 1)
    print(
        f"[PartSAM] {prefix} processed={processed}/{total} ({pct:.1f}%) "
        f"success={succeeded} failed={failed}"
    )


def _run_stage(
    *,
    stage_name: str,
    stage_sha: List[str],
    opt: edict,
    chunk_size: int,
    face_budget: int,
    tmp_root: str,
    logs_dir: str,
    results_dir: str,
    max_input_faces: int,
    extra_overrides: Optional[List[str]],
    timeout_sec: int,
    quality_gate_enabled: bool,
    retry_failed_chunks: bool,
    simplified_cache_dir: Optional[str],
) -> List[Dict]:
    if len(stage_sha) == 0:
        return []

    face_lookup: Optional[Dict[str, int]] = None
    if int(face_budget) > 0:
        face_lookup = {}
        face_count_cache: Dict[str, int] = {}
        for sha256 in stage_sha:
            face_lookup[sha256] = _estimate_partsam_input_faces(
                sha256,
                opt,
                max_input_faces=int(max_input_faces),
                simplified_cache_dir=simplified_cache_dir,
                face_count_cache=face_count_cache,
            )
        chunk_list = _build_face_budget_chunks(
            stage_sha,
            chunk_size=int(chunk_size),
            face_budget=int(face_budget),
            face_lookup=face_lookup,
        )
        print(
            f"[PartSAM] {stage_name} face-budget chunking enabled: "
            f"budget={int(face_budget)} chunk_count={len(chunk_list)}"
        )
    else:
        chunk_list = _chunks(stage_sha, int(chunk_size))

    stage_records: List[Dict] = []
    stage_ok = 0
    stage_fail = 0
    stage_start = time.time()

    pbar = tqdm(total=len(stage_sha), desc=f"PartSAM {stage_name}", dynamic_ncols=True)
    for i, chunk_sha in enumerate(chunk_list):
        label = f"{stage_name}_chunk_{i+1:04d}_of_{len(chunk_list):04d}"
        est_faces = None
        if face_lookup is not None:
            est_faces = int(sum(int(face_lookup.get(sha, 0)) for sha in chunk_sha))
        if est_faces is None:
            print(f"[PartSAM] {stage_name} chunk {i + 1}/{len(chunk_list)} | size={len(chunk_sha)}")
        else:
            print(
                f"[PartSAM] {stage_name} chunk {i + 1}/{len(chunk_list)} | "
                f"size={len(chunk_sha)} est_input_faces={est_faces}"
            )

        chunk_records = _process_chunk_recursive(
            chunk_sha,
            opt=opt,
            tmp_root=tmp_root,
            logs_dir=logs_dir,
            results_dir=results_dir,
            label=label,
            max_input_faces=max_input_faces,
            extra_overrides=extra_overrides,
            timeout_sec=timeout_sec,
            quality_gate_enabled=quality_gate_enabled,
            retry_failed_chunks=retry_failed_chunks,
            depth=0,
            simplified_cache_dir=simplified_cache_dir,
            face_lookup=face_lookup,
        )
        stage_records.extend(chunk_records)

        c_proc = len(chunk_records)
        c_ok = sum(1 for r in chunk_records if r["segmented"])
        c_fail = c_proc - c_ok
        stage_ok += c_ok
        stage_fail += c_fail

        pbar.update(c_proc)
        pbar.set_postfix({"ok": stage_ok, "fail": stage_fail})
        _print_progress(
            prefix=f"{stage_name} after chunk {i+1}/{len(chunk_list)}",
            processed=len(stage_records),
            total=len(stage_sha),
            succeeded=stage_ok,
            failed=stage_fail,
        )

    pbar.close()
    stage_elapsed = time.time() - stage_start
    per_obj = stage_elapsed / max(len(stage_sha), 1)
    print(
        f"[PartSAM] Stage {stage_name} done: objs={len(stage_sha)} "
        f"ok={stage_ok} fail={stage_fail} elapsed={stage_elapsed:.2f}s "
        f"({per_obj:.2f}s/obj)"
    )
    return stage_records


if __name__ == "__main__":
    dataset_utils = importlib.import_module(f"datasets.{sys.argv[1]}")

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Directory that contains metadata.csv and rendered meshes",
    )
    parser.add_argument(
        "--filter_low_aesthetic_score",
        type=float,
        default=None,
        help="Filter objects with aesthetic score lower than this value",
    )
    parser.add_argument(
        "--instances",
        type=str,
        default=None,
        help="Instances to process (comma list or text file)",
    )

    # PartSAM execution settings.
    parser.add_argument("--partsam_repo", type=str, required=True, help="Path to a cloned PartSAM repository")
    parser.add_argument(
        "--partsam_python",
        type=str,
        default="python",
        help="Python executable from the isolated PartSAM environment",
    )
    parser.add_argument("--partsam_config", type=str, default="partsam", help="PartSAM config name")
    parser.add_argument(
        "--partsam_config_dir",
        type=str,
        default="../configs",
        help="Config dir passed to evaluation/eval_everypart.py",
    )
    parser.add_argument(
        "--partsam_ckpt_path",
        type=str,
        default=None,
        help="Path to PartSAM checkpoint (defaults to <partsam_repo>/pretrained/model.safetensors)",
    )
    parser.add_argument(
        "--partsam_override",
        action="append",
        dest="partsam_overrides",
        default=[],
        help="Extra Hydra overrides, e.g. --partsam_override eval_params.iou_threshold=0.6",
    )
    parser.add_argument(
        "--chunk_size",
        type=int,
        default=0,
        help="Number of meshes per PartSAM invocation; 0 means all assigned meshes",
    )
    parser.add_argument(
        "--partsam_chunk_face_budget",
        type=int,
        default=0,
        help="Estimated input-face budget per main-stage PartSAM invocation (0 disables face-budget chunking).",
    )
    parser.add_argument(
        "--copy_inputs",
        action="store_true",
        help="Copy input meshes instead of symlinking into temp PartSAM input dir",
    )
    parser.add_argument(
        "--partsam_max_input_faces",
        type=int,
        default=0,
        help=(
            "If > 0, simplify each mesh to at most this many faces before PartSAM. "
            "Useful to avoid very slow/OOM objects."
        ),
    )
    parser.add_argument(
        "--keep_partsam_results",
        action="store_true",
        help="Keep files created under <partsam_repo>/results",
    )
    parser.add_argument(
        "--partsam_cuda_alloc_conf",
        type=str,
        default="expandable_segments:True",
        help="Sets PYTORCH_CUDA_ALLOC_CONF for PartSAM subprocess",
    )
    parser.add_argument(
        "--partsam_graph_cut_backend",
        type=str,
        choices=["baseline", "direct_igraph"],
        default="baseline",
        help="Graph-cut backend used when eval_params.use_graph_cut=True.",
    )
    parser.add_argument(
        "--partsam_post_workers",
        type=int,
        default=1,
        help="Number of CPU workers used for PartSAM post-processing inside each chunk.",
    )
    parser.add_argument(
        "--partsam_timeout_sec",
        type=int,
        default=0,
        help="Timeout for one PartSAM subprocess run (0 disables timeout)",
    )
    parser.add_argument(
        "--retry_failed_chunks",
        action="store_true",
        default=True,
        help="Retry failed chunks by recursively splitting unresolved objects (default: enabled)",
    )
    parser.add_argument(
        "--no_retry_failed_chunks",
        action="store_false",
        dest="retry_failed_chunks",
        help="Disable recursive split retries on failed chunks",
    )
    parser.add_argument(
        "--max_split_depth",
        type=int,
        default=8,
        help="Maximum recursion depth for failed chunk split retries",
    )
    parser.add_argument(
        "--partsam_mode",
        type=str,
        choices=["fast", "hybrid", "full"],
        default="hybrid",
        help=(
            "Segmentation strategy: fast (no graph-cut), full (graph-cut everywhere), "
            "hybrid (fast pass + selective graph-cut refine on failed/low-quality)."
        ),
    )
    parser.add_argument(
        "--partsam_refine_chunk_size",
        type=int,
        default=0,
        help="Object-count cap for hybrid refine stage chunks (0 means no object-count cap).",
    )
    parser.add_argument(
        "--partsam_refine_chunk_face_budget",
        type=int,
        default=50000,
        help="Estimated input-face budget per hybrid refine chunk (0 disables face-budget chunking).",
    )
    parser.add_argument(
        "--partsam_refine_max_input_faces",
        type=int,
        default=50000,
        help="Face cap used in hybrid refine stage (<=0 means use --partsam_max_input_faces).",
    )
    parser.add_argument(
        "--partsam_refine_timeout_sec",
        type=int,
        default=1800,
        help="Timeout per refine subprocess in hybrid mode (0 disables timeout).",
    )
    parser.add_argument(
        "--partsam_quality_min_labels",
        type=int,
        default=3,
        help="Hybrid quality gate: minimum number of distinct segment labels.",
    )
    parser.add_argument(
        "--partsam_quality_max_dominant_frac",
        type=float,
        default=0.98,
        help="Hybrid quality gate: max dominant-label face fraction.",
    )
    parser.add_argument(
        "--partsam_disable_quality_gate",
        action="store_true",
        help="In hybrid mode, refine only failed items and skip quality-gate refine candidates.",
    )

    dataset_utils.add_args(parser)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world_size", type=int, default=1)
    parser.add_argument(
        "--worker_id",
        type=int,
        default=None,
        help="Worker identifier used for logs/caches/output CSV. Defaults to rank.",
    )
    opt = parser.parse_args(sys.argv[2:])
    opt = edict(vars(opt))

    if opt.worker_id is None:
        opt.worker_id = int(opt.rank)

    opt.output_dir = os.path.abspath(opt.output_dir)
    opt.partsam_repo = os.path.abspath(opt.partsam_repo)
    opt.partsam_python = _resolve_python_executable(opt.partsam_python)
    if opt.partsam_ckpt_path is not None:
        opt.partsam_ckpt_path = os.path.abspath(opt.partsam_ckpt_path)

    if opt.partsam_ckpt_path is None:
        opt.partsam_ckpt_path = os.path.join(opt.partsam_repo, "pretrained", "model.safetensors")

    if not os.path.exists(opt.partsam_repo):
        raise ValueError(f"PartSAM repo not found: {opt.partsam_repo}")
    if not os.path.exists(opt.partsam_ckpt_path):
        raise ValueError(f"PartSAM checkpoint not found: {opt.partsam_ckpt_path}")
    if not os.path.exists(os.path.join(opt.output_dir, "metadata.csv")):
        raise ValueError("metadata.csv not found")
    if not os.path.exists(os.path.join(opt.output_dir, "renders")):
        raise ValueError("renders directory not found under output_dir")

    metadata = pd.read_csv(os.path.join(opt.output_dir, "metadata.csv"))
    if opt.instances is None:
        if opt.filter_low_aesthetic_score is not None:
            metadata = metadata[metadata["aesthetic_score"] >= opt.filter_low_aesthetic_score]
        if "rendered" not in metadata.columns:
            raise ValueError(
                "metadata.csv does not have rendered column, please run render.py and build_metadata.py first"
            )
        metadata = metadata[metadata["rendered"] == True]
        if "segmented" in metadata.columns:
            metadata = metadata[metadata["segmented"] == False]
    else:
        instances = _parse_instances(opt.instances)
        metadata = metadata[metadata["sha256"].isin(instances)]

    start = len(metadata) * opt.rank // opt.world_size
    end = len(metadata) * (opt.rank + 1) // opt.world_size
    metadata = metadata[start:end]

    os.makedirs(os.path.join(opt.output_dir, "segments"), exist_ok=True)

    records: List[Dict] = []
    pending_sha: List[str] = []
    for sha256 in copy.copy(metadata["sha256"].values):
        segment_rel = os.path.join("segments", f"{sha256}.ply")
        segment_abs = os.path.join(opt.output_dir, segment_rel)
        if os.path.exists(segment_abs):
            records.append(
                {
                    "sha256": sha256,
                    "segmented": True,
                    "segmented_path": segment_rel,
                    "segment_error": None,
                    "segment_log": None,
                }
            )
            continue

        mesh_path = os.path.join(opt.output_dir, "renders", sha256, "mesh.ply")
        if not os.path.exists(mesh_path):
            records.append(
                {
                    "sha256": sha256,
                    "segmented": False,
                    "segmented_path": None,
                    "segment_error": "missing_mesh",
                    "segment_log": None,
                }
            )
            continue

        pending_sha.append(sha256)

    print(f"[PartSAM] Assigned objects: {len(metadata)}")
    print(f"[PartSAM] Already segmented: {sum(1 for r in records if r['segmented'])}")
    print(f"[PartSAM] Missing mesh: {sum(1 for r in records if r.get('segment_error') == 'missing_mesh')}")
    print(f"[PartSAM] To process: {len(pending_sha)}")

    csv_path = os.path.join(opt.output_dir, f"segmented_{opt.worker_id}.csv")
    _write_records(records, csv_path)

    processed = 0
    succeeded = 0
    failed = 0

    records_by_sha: Dict[str, Dict] = {r["sha256"]: r for r in records}

    if len(pending_sha) > 0:
        if int(opt.chunk_size) <= 0 and int(opt.partsam_chunk_face_budget) <= 0 and len(pending_sha) > 128:
            print(
                "[PartSAM] WARNING: chunk_size=0 will run all meshes in one invocation. "
                "For large datasets use e.g. --chunk_size 16 or 32."
            )

        tmp_root = os.path.join(opt.output_dir, "_partsam_tmp", f"rank_{opt.worker_id}")
        logs_dir = os.path.join(opt.output_dir, "_partsam_logs", f"rank_{opt.worker_id}")
        results_dir = os.path.join(opt.partsam_repo, "results")
        simplified_cache_dir = os.path.join(opt.output_dir, "_partsam_cache", f"rank_{opt.worker_id}")
        os.makedirs(tmp_root, exist_ok=True)
        os.makedirs(logs_dir, exist_ok=True)
        os.makedirs(results_dir, exist_ok=True)
        os.makedirs(simplified_cache_dir, exist_ok=True)

        mode = str(opt.partsam_mode).lower()
        quality_gate_enabled = not bool(opt.partsam_disable_quality_gate)
        print(f"[PartSAM] mode={mode} quality_gate_enabled={quality_gate_enabled}")

        if mode == "fast":
            stage_records = _run_stage(
                stage_name="fast",
                stage_sha=pending_sha,
                opt=opt,
                chunk_size=int(opt.chunk_size),
                face_budget=int(opt.partsam_chunk_face_budget),
                tmp_root=tmp_root,
                logs_dir=logs_dir,
                results_dir=results_dir,
                max_input_faces=int(opt.partsam_max_input_faces),
                extra_overrides=["eval_params.use_graph_cut=False"],
                timeout_sec=int(opt.partsam_timeout_sec),
                quality_gate_enabled=False,
                retry_failed_chunks=bool(opt.retry_failed_chunks),
                simplified_cache_dir=simplified_cache_dir,
            )
            for rec in stage_records:
                records_by_sha[rec["sha256"]] = rec

        elif mode == "full":
            stage_records = _run_stage(
                stage_name="full",
                stage_sha=pending_sha,
                opt=opt,
                chunk_size=int(opt.chunk_size),
                face_budget=int(opt.partsam_chunk_face_budget),
                tmp_root=tmp_root,
                logs_dir=logs_dir,
                results_dir=results_dir,
                max_input_faces=int(opt.partsam_max_input_faces),
                extra_overrides=["eval_params.use_graph_cut=True"],
                timeout_sec=int(opt.partsam_timeout_sec),
                quality_gate_enabled=False,
                retry_failed_chunks=bool(opt.retry_failed_chunks),
                simplified_cache_dir=simplified_cache_dir,
            )
            for rec in stage_records:
                records_by_sha[rec["sha256"]] = rec

        elif mode == "hybrid":
            fast_records = _run_stage(
                stage_name="hybrid_fast",
                stage_sha=pending_sha,
                opt=opt,
                chunk_size=int(opt.chunk_size),
                face_budget=int(opt.partsam_chunk_face_budget),
                tmp_root=tmp_root,
                logs_dir=logs_dir,
                results_dir=results_dir,
                max_input_faces=int(opt.partsam_max_input_faces),
                extra_overrides=["eval_params.use_graph_cut=False"],
                timeout_sec=int(opt.partsam_timeout_sec),
                quality_gate_enabled=quality_gate_enabled,
                retry_failed_chunks=bool(opt.retry_failed_chunks),
                simplified_cache_dir=simplified_cache_dir,
            )
            for rec in fast_records:
                records_by_sha[rec["sha256"]] = rec

            refine_pending = [
                sha for sha in pending_sha
                if not records_by_sha.get(sha, {}).get("segmented", False)
            ]
            print(f"[PartSAM] hybrid refine candidates: {len(refine_pending)}")

            if len(refine_pending) > 0:
                refine_max_faces = int(opt.partsam_refine_max_input_faces)
                if refine_max_faces <= 0:
                    refine_max_faces = int(opt.partsam_max_input_faces)
                refine_timeout = int(opt.partsam_refine_timeout_sec)
                if refine_timeout <= 0:
                    refine_timeout = int(opt.partsam_timeout_sec)

                refine_records = _run_stage(
                    stage_name="hybrid_refine",
                    stage_sha=refine_pending,
                    opt=opt,
                    chunk_size=int(opt.partsam_refine_chunk_size),
                    face_budget=int(opt.partsam_refine_chunk_face_budget),
                    tmp_root=tmp_root,
                    logs_dir=logs_dir,
                    results_dir=results_dir,
                    max_input_faces=refine_max_faces,
                    extra_overrides=["eval_params.use_graph_cut=True"],
                    timeout_sec=refine_timeout,
                    quality_gate_enabled=False,
                    retry_failed_chunks=bool(opt.retry_failed_chunks),
                    simplified_cache_dir=simplified_cache_dir,
                )
                for rec in refine_records:
                    records_by_sha[rec["sha256"]] = rec
        else:
            raise ValueError(f"Unknown partsam_mode: {opt.partsam_mode}")

        records = [records_by_sha[k] for k in sorted(records_by_sha.keys())]
        _write_records(records, csv_path)

    # Final summary
    reason_counter = Counter(r.get("segment_error") for r in records if not r.get("segmented", False))

    print("[PartSAM] Summary")
    print(f"[PartSAM]   Assigned: {len(metadata)}")
    print(f"[PartSAM]   Final segmented: {sum(1 for r in records if r['segmented'])}")
    print(f"[PartSAM]   Final failed: {sum(1 for r in records if not r['segmented'])}")
    if len(reason_counter) > 0:
        for reason, cnt in sorted(reason_counter.items(), key=lambda x: (str(x[0]), x[1])):
            print(f"[PartSAM]   failure[{reason}]: {cnt}")

    _write_records(records, csv_path)
    print(f"[PartSAM] Wrote records: {len(records)} -> {csv_path}")
