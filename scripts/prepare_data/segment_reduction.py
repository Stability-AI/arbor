import argparse
import copy
import importlib
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import open3d as o3d
import pandas as pd
import trimesh
from easydict import EasyDict as edict
from PIL import Image, ImageDraw
from tqdm import tqdm

try:
    import mesh_reduction as meshred
except ModuleNotFoundError:
    sys.path.insert(0, os.path.dirname(__file__))
    import mesh_reduction as meshred


def _read_ply_face_count_and_size(path: str) -> Tuple[Optional[int], Optional[int], Optional[str]]:
    try:
        size_bytes = int(os.path.getsize(path))
        with open(path, "rb") as f:
            for _ in range(256):
                line = f.readline()
                if not line:
                    break
                if line.startswith(b"element face "):
                    return int(line.split()[2]), size_bytes, None
                if line.strip() == b"end_header":
                    break
        return None, size_bytes, "no_face_header"
    except FileNotFoundError:
        return None, None, "missing"
    except Exception as e:
        return None, None, type(e).__name__


def _blank_snapshot(resolution: int) -> np.ndarray:
    return np.zeros((resolution * 2, resolution * 2, 3), dtype=np.uint8)


def _load_segmented_trimesh(path: str) -> trimesh.Trimesh:
    mesh = trimesh.load(path, force="mesh", process=False)
    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.dump(concatenate=True)
    return mesh


def _extract_face_rgb(mesh: trimesh.Trimesh) -> Optional[np.ndarray]:
    if mesh.visual is None:
        return None

    face_colors = getattr(mesh.visual, "face_colors", None)
    if face_colors is not None:
        face_colors = np.asarray(face_colors)
        if face_colors.ndim == 2 and face_colors.shape[0] == len(mesh.faces) and face_colors.shape[1] >= 3:
            return face_colors[:, :3].astype(np.uint8, copy=False)

    vertex_colors = getattr(mesh.visual, "vertex_colors", None)
    if vertex_colors is None:
        return None
    vertex_colors = np.asarray(vertex_colors)
    if vertex_colors.ndim != 2 or vertex_colors.shape[0] != len(mesh.vertices) or vertex_colors.shape[1] < 3:
        return None
    rgb = vertex_colors[mesh.faces][:, :, :3].mean(axis=1)
    return np.rint(np.clip(rgb, 0.0, 255.0)).astype(np.uint8)


def _build_colored_o3d_submesh(
    verts: np.ndarray,
    faces: np.ndarray,
    color_rgb: np.ndarray,
) -> o3d.geometry.TriangleMesh:
    used = np.unique(faces.reshape(-1))
    remap = np.full((verts.shape[0],), -1, dtype=np.int64)
    remap[used] = np.arange(used.shape[0], dtype=np.int64)
    sub_verts = verts[used]
    sub_faces = remap[faces]

    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(sub_verts.astype(np.float64, copy=False))
    mesh.triangles = o3d.utility.Vector3iVector(sub_faces.astype(np.int32, copy=False))
    color = (np.asarray(color_rgb, dtype=np.float64) / 255.0).reshape(1, 3)
    mesh.vertex_colors = o3d.utility.Vector3dVector(np.repeat(color, repeats=sub_verts.shape[0], axis=0))
    return meshred._clean_mesh(mesh)


def _o3d_to_trimesh(mesh: o3d.geometry.TriangleMesh) -> trimesh.Trimesh:
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.triangles, dtype=np.int64)
    vertex_colors = None
    if mesh.has_vertex_colors():
        colors = np.asarray(mesh.vertex_colors, dtype=np.float64)
        if colors.ndim == 2 and colors.shape[0] == verts.shape[0]:
            colors = np.clip(np.rint(colors * 255.0), 0.0, 255.0).astype(np.uint8)
            alpha = np.full((colors.shape[0], 1), 255, dtype=np.uint8)
            vertex_colors = np.concatenate([colors[:, :3], alpha], axis=1)
    return trimesh.Trimesh(vertices=verts, faces=faces, vertex_colors=vertex_colors, process=False)


def _merge_colored_meshes(meshes: Sequence[o3d.geometry.TriangleMesh]) -> o3d.geometry.TriangleMesh:
    all_verts: List[np.ndarray] = []
    all_faces: List[np.ndarray] = []
    all_colors: List[np.ndarray] = []
    vert_offset = 0
    for mesh in meshes:
        verts = np.asarray(mesh.vertices, dtype=np.float64)
        faces = np.asarray(mesh.triangles, dtype=np.int64)
        if verts.shape[0] == 0 or faces.shape[0] == 0:
            continue
        colors = None
        if mesh.has_vertex_colors():
            colors = np.asarray(mesh.vertex_colors, dtype=np.float64)
        if colors is None or colors.shape[0] != verts.shape[0]:
            colors = np.full((verts.shape[0], 3), 0.7, dtype=np.float64)
        all_verts.append(verts)
        all_faces.append(faces + vert_offset)
        all_colors.append(colors[:, :3])
        vert_offset += verts.shape[0]

    merged = o3d.geometry.TriangleMesh()
    if len(all_verts) == 0:
        return merged
    merged.vertices = o3d.utility.Vector3dVector(np.concatenate(all_verts, axis=0))
    merged.triangles = o3d.utility.Vector3iVector(np.concatenate(all_faces, axis=0).astype(np.int32, copy=False))
    merged.vertex_colors = o3d.utility.Vector3dVector(np.concatenate(all_colors, axis=0))
    return meshred._clean_mesh(merged)


def _adaptive_min_faces(num_labels: int, max_faces: int, requested_min: int, hard_min: int) -> int:
    if num_labels <= 0 or max_faces <= 0:
        return max(1, hard_min)
    requested_min = max(1, int(requested_min))
    hard_min = max(1, int(hard_min))
    if num_labels * requested_min <= max_faces:
        return requested_min
    return max(hard_min, max_faces // max(num_labels, 1))


def _allocate_face_budgets(
    source_counts: np.ndarray,
    *,
    max_faces: int,
    requested_min_faces_per_label: int,
    hard_min_faces_per_label: int,
) -> np.ndarray:
    source_counts = np.asarray(source_counts, dtype=np.int64)
    if source_counts.size == 0:
        return np.zeros((0,), dtype=np.int64)
    if int(source_counts.sum()) <= int(max_faces):
        return source_counts.copy()

    min_faces = _adaptive_min_faces(
        num_labels=int(source_counts.shape[0]),
        max_faces=int(max_faces),
        requested_min=int(requested_min_faces_per_label),
        hard_min=int(hard_min_faces_per_label),
    )
    base = np.minimum(source_counts, int(min_faces)).astype(np.int64)
    total_base = int(base.sum())
    if total_base >= int(max_faces):
        budgets = np.ones_like(source_counts, dtype=np.int64)
        order = np.argsort(-source_counts)
        extra = int(max_faces) - int(budgets.sum())
        idx = 0
        while extra > 0 and idx < len(order):
            budgets[order[idx]] += 1
            extra -= 1
            idx += 1
            if idx >= len(order):
                idx = 0
        return np.minimum(budgets, source_counts)

    remaining = int(max_faces) - total_base
    residual = np.maximum(source_counts - base, 0)
    residual_total = int(residual.sum())
    budgets = base.copy()
    if residual_total <= 0 or remaining <= 0:
        return np.minimum(budgets, source_counts)

    fractional = residual.astype(np.float64) / float(residual_total)
    extra = np.floor(fractional * remaining).astype(np.int64)
    budgets += np.minimum(extra, residual)
    leftover = int(max_faces) - int(budgets.sum())
    if leftover > 0:
        remainder = fractional * remaining - extra.astype(np.float64)
        order = np.argsort(-remainder)
        for idx in order.tolist():
            if leftover <= 0:
                break
            if budgets[idx] < source_counts[idx]:
                budgets[idx] += 1
                leftover -= 1
    return np.minimum(budgets, source_counts)


def _simplify_label_mesh(
    mesh: o3d.geometry.TriangleMesh,
    target_faces: int,
    *,
    backend: str,
) -> Tuple[o3d.geometry.TriangleMesh, bool]:
    in_faces = int(np.asarray(mesh.triangles).shape[0])
    if target_faces <= 0 or in_faces <= target_faces:
        return mesh, False

    if backend == "trimesh":
        try:
            tmesh = _o3d_to_trimesh(mesh)
            simplified = tmesh.simplify_quadric_decimation(int(target_faces))
            if simplified is not None and len(simplified.faces) > 0:
                color_rgb = np.rint(np.asarray(mesh.vertex_colors)[0] * 255.0).astype(np.uint8)
                out = _build_colored_o3d_submesh(
                    np.asarray(simplified.vertices, dtype=np.float64),
                    np.asarray(simplified.faces, dtype=np.int64),
                    color_rgb=color_rgb,
                )
                if int(np.asarray(out.triangles).shape[0]) > 0:
                    return out, True
        except Exception:
            pass

    out, simplified, _, _, _ = meshred._maybe_simplify_mesh(
        o3d.geometry.TriangleMesh(mesh),
        target_faces=int(target_faces),
        method="quadric",
    )
    return out, bool(simplified)


def _build_segmented_v2_mesh(
    mesh: trimesh.Trimesh,
    *,
    max_faces: int,
    backend: str,
    requested_min_faces_per_label: int,
    hard_min_faces_per_label: int,
) -> Tuple[Optional[o3d.geometry.TriangleMesh], Dict[str, object]]:
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    face_rgb = _extract_face_rgb(mesh)
    if verts.shape[0] == 0 or faces.shape[0] == 0 or face_rgb is None:
        return None, {"reason": "missing_face_rgb"}

    unique_colors, color_ids = np.unique(face_rgb, axis=0, return_inverse=True)
    if unique_colors.shape[0] > int(max_faces):
        return None, {"reason": "too_many_labels_for_cap"}
    source_counts = np.bincount(color_ids, minlength=unique_colors.shape[0]).astype(np.int64)
    budgets = _allocate_face_budgets(
        source_counts,
        max_faces=int(max_faces),
        requested_min_faces_per_label=int(requested_min_faces_per_label),
        hard_min_faces_per_label=int(hard_min_faces_per_label),
    )

    reduced_parts: List[o3d.geometry.TriangleMesh] = []
    simplified_any = False
    per_label_records: List[Tuple[int, int]] = []
    for label_idx, color_rgb in enumerate(unique_colors):
        tri_idx = np.flatnonzero(color_ids == label_idx)
        label_faces = faces[tri_idx]
        label_mesh = _build_colored_o3d_submesh(verts, label_faces, color_rgb)
        target_faces = int(max(1, budgets[label_idx]))
        reduced_mesh, simplified = _simplify_label_mesh(label_mesh, target_faces=target_faces, backend=backend)
        reduced_faces = int(np.asarray(reduced_mesh.triangles).shape[0])
        if reduced_faces <= 0:
            return None, {"reason": "label_collapsed", "label_rgb": tuple(int(v) for v in color_rgb[:3])}
        reduced_parts.append(reduced_mesh)
        simplified_any = simplified_any or bool(simplified)
        per_label_records.append((int(source_counts[label_idx]), int(reduced_faces)))

    merged = _merge_colored_meshes(reduced_parts)
    out_faces = int(np.asarray(merged.triangles).shape[0])
    if out_faces <= 0:
        return None, {"reason": "merged_empty"}

    out_face_rgb = _extract_face_rgb(_o3d_to_trimesh(merged))
    if out_face_rgb is None:
        return None, {"reason": "missing_output_face_rgb"}
    out_unique = np.unique(out_face_rgb, axis=0)

    source_label_set = {tuple(int(v) for v in rgb[:3]) for rgb in unique_colors}
    out_label_set = {tuple(int(v) for v in rgb[:3]) for rgb in out_unique}
    missing_labels = sorted(source_label_set - out_label_set)

    return merged, {
        "reason": "simplified" if simplified_any else "copied_below_threshold",
        "source_num_labels": int(unique_colors.shape[0]),
        "output_num_labels": int(out_unique.shape[0]),
        "missing_labels": missing_labels,
        "exact_label_set_preserved": len(missing_labels) == 0 and source_label_set == out_label_set,
        "per_label_face_counts": per_label_records,
    }


def _render_snapshot_np(mesh: o3d.geometry.TriangleMesh, resolution: int, *, use_vertex_colors: bool) -> np.ndarray:
    render_mesh = o3d.geometry.TriangleMesh(mesh)
    tris_count = int(np.asarray(render_mesh.triangles).shape[0])
    if tris_count > 25000:
        render_mesh, _, _, _, _ = meshred._maybe_simplify_mesh(render_mesh, target_faces=25000, method="quadric")

    verts = np.asarray(render_mesh.vertices, dtype=np.float64)
    tris = np.asarray(render_mesh.triangles, dtype=np.int64)
    if verts.size == 0 or tris.size == 0:
        return np.zeros((resolution * 2, resolution * 2, 3), dtype=np.uint8)

    mins = verts.min(axis=0)
    maxs = verts.max(axis=0)
    center = 0.5 * (mins + maxs)
    span = max(float(np.max(maxs - mins)), 1e-6)
    verts_n = (verts - center) / span
    faces = verts_n[tris]

    face_colors = None
    if use_vertex_colors and render_mesh.has_vertex_colors():
        colors = np.asarray(render_mesh.vertex_colors, dtype=np.float64)
        if colors.ndim == 2 and colors.shape[0] == verts.shape[0]:
            face_colors = np.clip(colors[tris].mean(axis=1), 0.0, 1.0)

    fig = plt.figure(figsize=(4, 4), dpi=resolution / 2)
    fig.patch.set_facecolor((0.05, 0.05, 0.05))
    views = [(20, 35), (20, 125), (20, 215), (70, 35)]
    for i, (elev, azim) in enumerate(views, start=1):
        ax = fig.add_subplot(2, 2, i, projection="3d")
        ax.set_facecolor((0.05, 0.05, 0.05))
        poly = Poly3DCollection(faces, linewidths=0.0)
        if face_colors is not None:
            poly.set_facecolor(face_colors)
            poly.set_edgecolor(face_colors)
        else:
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


def _make_overview(rows: Sequence[Dict[str, object]], out_path: str, resolution: int) -> None:
    if len(rows) == 0:
        return

    cols = 4
    cell_w = resolution * 2 + 32
    cell_h = resolution * 2 + 164
    header_h = 42
    canvas = Image.new("RGB", (cols * cell_w, header_h + len(rows) * cell_h), (12, 12, 12))
    draw = ImageDraw.Draw(canvas)

    headers = ["Source Mesh", "Segmented V2", "Source Labels", "Segmented V2 Labels"]
    for c, title in enumerate(headers):
        draw.rectangle([c * cell_w, 0, (c + 1) * cell_w, header_h], fill=(22, 22, 22))
        draw.text((12 + c * cell_w, 12), title, fill=(240, 240, 240))

    for r, row in enumerate(rows):
        y0 = header_h + r * cell_h
        images = [
            row["source_mesh_image"],
            row["reduced_mesh_image"],
            row["source_label_image"],
            row["reduced_label_image"],
        ]
        for c, image in enumerate(images):
            canvas.paste(Image.fromarray(image), (c * cell_w + 16, y0 + 52))

        lines = [
            f'{row["dataset"]}:{row["sha256"]}',
            f'faces {row["faces_in"]} -> {row["faces_out"]} ({row["face_reduction_pct"]:.1f}% cut)',
            f'labels {row["labels_in"]} -> {row["labels_out"]} | missing {row["missing_labels"]}',
            f'exact labels {row["exact_labels"]}',
            f'bytes {row["bytes_in_mb"]:.2f}MB -> {row["bytes_out_mb"]:.2f}MB',
            f'build {row["build_ms"]:.1f}ms | backend {row["backend"]}',
            f'center {row["center_rel"]:.5f} | extent {row["extent_rel"]:.5f} | area {row["area_rel"]:.5f}',
        ]
        meshred._draw_text_block(draw, (16, y0 + 10), lines)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    canvas.save(out_path)


def _load_metadata(output_dir: str) -> Optional[pd.DataFrame]:
    metadata_path = os.path.join(output_dir, "metadata.csv")
    if not os.path.exists(metadata_path):
        return None
    return pd.read_csv(metadata_path, low_memory=False)


def _select_instances(output_dir: str, metadata: Optional[pd.DataFrame], instances_arg: Optional[str], rank: int, world_size: int) -> List[str]:
    instances = meshred._parse_instances(instances_arg)
    if instances is not None:
        return instances

    if metadata is not None and "segmented_path" in metadata.columns:
        metadata = metadata[metadata["segmented_path"].notna()]
        instances = metadata["sha256"].astype(str).tolist()
    else:
        segments_root = os.path.join(output_dir, "segments")
        instances = [
            os.path.splitext(f)[0] for f in sorted(os.listdir(segments_root))
            if f.endswith(".ply")
        ]

    start = len(instances) * rank // world_size
    end = len(instances) * (rank + 1) // world_size
    return instances[start:end]


def _pick_backend(
    instances: Sequence[str],
    opt: edict,
    metadata_by_sha: Dict[str, pd.Series],
) -> str:
    if str(opt.backend).lower() != "auto":
        return str(opt.backend).lower()

    ranked = []
    prefilter_max_faces = int(getattr(opt, "prefilter_max_faces", 0) or 0)
    for instance in instances:
        row = metadata_by_sha.get(instance)
        if row is not None and isinstance(row.get("segmented_path"), str) and row.get("segmented_path"):
            src_path = row.get("segmented_path")
            src_path = src_path if os.path.isabs(src_path) else os.path.join(opt.output_dir, src_path)
        else:
            src_path = os.path.join(opt.output_dir, "segments", f"{instance}.ply")
        face_count, size, _ = _read_ply_face_count_and_size(src_path)
        if prefilter_max_faces > 0 and face_count is not None and int(face_count) > prefilter_max_faces:
            continue
        ranked.append((int(size or 0), instance))
    ranked.sort(reverse=True)
    sample_instances = [instance for _, instance in ranked[: int(max(1, opt.backend_benchmark_samples))]]
    if len(sample_instances) == 0:
        print("[segments_v2] backend auto-benchmark found no reducible instances under prefilter; defaulting to open3d")
        return "open3d"

    candidates = ["open3d", "trimesh"]
    scores: Dict[str, Tuple[int, float]] = {}
    for backend in candidates:
        accepted = 0
        runtime = 0.0
        for instance in sample_instances:
            row = metadata_by_sha.get(instance)
            record = _process_instance(instance, opt, row, backend_override=backend, write_output=False)
            if record is None:
                continue
            if str(record.get("segmented_v2_reason")) == "prefilter_face_cap":
                continue
            runtime += float(record["segmented_v2_build_runtime_s"])
            if bool(record["segmented_v2_available"]):
                accepted += 1
        scores[backend] = (accepted, runtime)

    ranked = sorted(scores.items(), key=lambda item: (-item[1][0], item[1][1], item[0]))
    chosen = ranked[0][0]
    print(f"[segments_v2] backend auto-benchmark scores: {scores} -> chosen={chosen}")
    return chosen


def _process_instance(
    instance: str,
    opt: edict,
    metadata_row: Optional[pd.Series],
    *,
    backend_override: Optional[str] = None,
    write_output: bool = True,
) -> Optional[Dict[str, object]]:
    if metadata_row is not None and isinstance(metadata_row.get("segmented_path"), str) and metadata_row.get("segmented_path"):
        segmented_path = metadata_row.get("segmented_path")
        segmented_path = segmented_path if os.path.isabs(segmented_path) else os.path.join(opt.output_dir, segmented_path)
    else:
        segmented_path = os.path.join(opt.output_dir, "segments", f"{instance}.ply")
    if not os.path.exists(segmented_path):
        return None

    segmented_v2_path = os.path.join(opt.output_dir, opt.segmented_v2_subdir, f"{instance}.ply")
    if opt.skip_existing and not opt.overwrite and os.path.exists(segmented_v2_path) and write_output:
        return None

    t0 = time.perf_counter()
    source_faces_header, source_bytes_header, source_header_error = _read_ply_face_count_and_size(segmented_path)
    prefilter_max_faces = int(getattr(opt, "prefilter_max_faces", 0) or 0)
    source_bytes = int(source_bytes_header or 0)

    if source_header_error == "missing":
        return None

    if source_faces_header is not None and prefilter_max_faces > 0 and int(source_faces_header) > prefilter_max_faces:
        dt = time.perf_counter() - t0
        blank = _blank_snapshot(int(opt.resolution))
        dataset_name = str(metadata_row.get("root_id")) if metadata_row is not None and isinstance(metadata_row.get("root_id"), str) else str(opt.dataset_name or "dataset")
        return {
            "sha256": instance,
            "segmented_v2_available": False,
            "segmented_v2_path": None,
            "segmented_v2_face_count": 0,
            "segmented_v2_face_ratio": 0.0,
            "segmented_v2_size_bytes": 0,
            "segmented_v2_reason": "prefilter_face_cap",
            "segmented_v2_center_rel_error": None,
            "segmented_v2_extent_rel_error": None,
            "segmented_v2_area_rel_error": None,
            "segmented_v2_num_labels_in": None,
            "segmented_v2_num_labels_out": None,
            "segmented_v2_missing_label_count": None,
            "segmented_v2_exact_label_set_preserved": None,
            "segmented_v2_backend": "prefilter",
            "segmented_v2_build_runtime_s": float(dt),
            "segmented_v2_source_face_count": int(source_faces_header),
            "segmented_v2_source_size_bytes": int(source_bytes),
            "source_mesh_path": segmented_path,
            "reduced_mesh_path": None,
            "source_mesh_image": blank,
            "reduced_mesh_image": blank,
            "source_label_image": blank,
            "reduced_label_image": blank,
            "dataset": dataset_name,
            "labels_in": None,
            "labels_out": None,
            "missing_labels": None,
            "exact_labels": None,
            "faces_in": int(source_faces_header),
            "faces_out": 0,
            "face_reduction_pct": 100.0,
            "bytes_in_mb": float(source_bytes) / (1024.0 * 1024.0),
            "bytes_out_mb": 0.0,
            "build_ms": 1000.0 * float(dt),
            "backend": "prefilter",
            "center_rel": float("inf"),
            "extent_rel": float("inf"),
            "area_rel": float("inf"),
        }

    source_mesh = _load_segmented_trimesh(segmented_path)
    face_rgb = _extract_face_rgb(source_mesh)
    if face_rgb is None:
        reason = "missing_face_rgb"
        return {
            "sha256": instance,
            "segmented_v2_available": False,
            "segmented_v2_path": None,
            "segmented_v2_reason": reason,
            "segmented_v2_build_runtime_s": float(time.perf_counter() - t0),
        }

    source_mesh_o3d = o3d.geometry.TriangleMesh()
    source_mesh_o3d.vertices = o3d.utility.Vector3dVector(np.asarray(source_mesh.vertices, dtype=np.float64))
    source_mesh_o3d.triangles = o3d.utility.Vector3iVector(np.asarray(source_mesh.faces, dtype=np.int32))
    if face_rgb is not None:
        src_colors = np.asarray(source_mesh.visual.vertex_colors, dtype=np.float64)[:, :3] / 255.0
        if src_colors.shape[0] == len(source_mesh.vertices):
            source_mesh_o3d.vertex_colors = o3d.utility.Vector3dVector(src_colors)
    source_mesh_o3d = meshred._clean_mesh(source_mesh_o3d)

    source_faces = int(len(source_mesh.faces))
    if source_bytes <= 0:
        source_bytes = int(os.path.getsize(segmented_path))
    backend = str(backend_override or opt.backend).lower()

    if source_faces <= int(opt.max_faces):
        reduced_mesh = source_mesh_o3d
        extra = {
            "reason": "copied_below_threshold",
            "source_num_labels": int(np.unique(face_rgb, axis=0).shape[0]),
            "output_num_labels": int(np.unique(face_rgb, axis=0).shape[0]),
            "missing_labels": [],
            "exact_label_set_preserved": True,
        }
    else:
        reduced_mesh, extra = _build_segmented_v2_mesh(
            source_mesh,
            max_faces=int(opt.max_faces),
            backend=backend,
            requested_min_faces_per_label=int(opt.min_faces_per_label),
            hard_min_faces_per_label=int(opt.hard_min_faces_per_label),
        )

    reduced_faces = int(np.asarray(reduced_mesh.triangles).shape[0]) if reduced_mesh is not None else 0
    reduced_bytes = 0
    reduced_available = False

    center_rel = None
    extent_rel = None
    area_rel = None
    if reduced_mesh is not None and reduced_faces > 0:
        _, _, center_in, extent_in = meshred._mesh_bounds(source_mesh_o3d)
        _, _, center_out, extent_out = meshred._mesh_bounds(reduced_mesh)
        scale = max(float(np.linalg.norm(extent_in)), 1e-12)
        center_rel = float(np.linalg.norm(center_out - center_in) / scale)
        extent_rel = float(np.max(np.abs(extent_out - extent_in)) / max(float(np.max(np.abs(extent_in))), 1e-12))
        area_in = meshred._mesh_surface_area(source_mesh_o3d)
        area_out = meshred._mesh_surface_area(reduced_mesh)
        area_rel = float(abs(area_out - area_in) / max(area_in, 1e-12))

    reject_reason = None
    if reduced_mesh is None or reduced_faces <= 0:
        reject_reason = extra.get("reason", "reduce_failed")
    elif reduced_faces > int(opt.max_faces):
        reject_reason = "over_face_cap"
    elif not bool(extra.get("exact_label_set_preserved", False)):
        reject_reason = "label_set_mismatch"
    elif center_rel is None or center_rel > float(opt.max_center_rel_error):
        reject_reason = "center_error"
    elif extent_rel is None or extent_rel > float(opt.max_extent_rel_error):
        reject_reason = "extent_error"
    elif area_rel is None or area_rel > float(opt.max_area_rel_error):
        reject_reason = "area_error"

    if reject_reason is None and write_output:
        os.makedirs(os.path.dirname(segmented_v2_path), exist_ok=True)
        o3d.io.write_triangle_mesh(segmented_v2_path, reduced_mesh)
        reduced_available = os.path.exists(segmented_v2_path)
        if reduced_available:
            reduced_bytes = int(os.path.getsize(segmented_v2_path))
    elif reject_reason is None:
        reduced_available = True
        reduced_bytes = source_bytes

    dt = time.perf_counter() - t0

    source_label_image = _render_snapshot_np(source_mesh_o3d, int(opt.resolution), use_vertex_colors=True)
    source_mesh_image = _render_snapshot_np(source_mesh_o3d, int(opt.resolution), use_vertex_colors=False)
    if reduced_mesh is not None and reduced_faces > 0:
        reduced_label_image = _render_snapshot_np(reduced_mesh, int(opt.resolution), use_vertex_colors=True)
        reduced_mesh_image = _render_snapshot_np(reduced_mesh, int(opt.resolution), use_vertex_colors=False)
    else:
        blank = np.zeros_like(source_mesh_image)
        reduced_label_image = blank
        reduced_mesh_image = blank

    if metadata_row is not None and isinstance(metadata_row.get("root_id"), str):
        dataset_name = str(metadata_row.get("root_id"))
    else:
        dataset_name = str(opt.dataset_name or "dataset")

    return {
        "sha256": instance,
        "segmented_v2_available": bool(reduced_available),
        "segmented_v2_path": os.path.join(opt.segmented_v2_subdir, f"{instance}.ply") if reduced_available else None,
        "segmented_v2_face_count": int(reduced_faces),
        "segmented_v2_face_ratio": float(reduced_faces) / max(1, int(source_faces)) if reduced_faces > 0 else None,
        "segmented_v2_size_bytes": int(reduced_bytes),
        "segmented_v2_reason": reject_reason or extra.get("reason"),
        "segmented_v2_center_rel_error": center_rel,
        "segmented_v2_extent_rel_error": extent_rel,
        "segmented_v2_area_rel_error": area_rel,
        "segmented_v2_num_labels_in": int(extra.get("source_num_labels", 0)),
        "segmented_v2_num_labels_out": int(extra.get("output_num_labels", 0)),
        "segmented_v2_missing_label_count": int(len(extra.get("missing_labels", []))),
        "segmented_v2_exact_label_set_preserved": bool(extra.get("exact_label_set_preserved", False)),
        "segmented_v2_backend": backend,
        "segmented_v2_build_runtime_s": float(dt),
        "segmented_v2_source_face_count": int(source_faces),
        "segmented_v2_source_size_bytes": int(source_bytes),
        "source_mesh_path": segmented_path,
        "reduced_mesh_path": segmented_v2_path if reduced_available and write_output else segmented_path,
        "source_mesh_image": source_mesh_image,
        "reduced_mesh_image": reduced_mesh_image,
        "source_label_image": source_label_image,
        "reduced_label_image": reduced_label_image,
        "dataset": dataset_name,
        "labels_in": int(extra.get("source_num_labels", 0)),
        "labels_out": int(extra.get("output_num_labels", 0)),
        "missing_labels": int(len(extra.get("missing_labels", []))),
        "exact_labels": bool(extra.get("exact_label_set_preserved", False)),
        "faces_in": int(source_faces),
        "faces_out": int(reduced_faces),
        "face_reduction_pct": 100.0 * (1.0 - (float(reduced_faces) / max(1, int(source_faces)))) if reduced_faces > 0 else 100.0,
        "bytes_in_mb": float(source_bytes) / (1024.0 * 1024.0),
        "bytes_out_mb": float(reduced_bytes or source_bytes) / (1024.0 * 1024.0),
        "build_ms": 1000.0 * float(dt),
        "backend": backend,
        "center_rel": float(center_rel) if center_rel is not None else float("inf"),
        "extent_rel": float(extent_rel) if extent_rel is not None else float("inf"),
        "area_rel": float(area_rel) if area_rel is not None else float("inf"),
    }


def _write_records(records: List[Dict[str, object]], output_dir: str, rank: int) -> str:
    rows = []
    for row in records:
        rows.append({k: v for k, v in row.items() if not k.endswith("_image") and k not in {
            "source_mesh_path",
            "reduced_mesh_path",
            "dataset",
            "labels_in",
            "labels_out",
            "missing_labels",
            "exact_labels",
            "faces_in",
            "faces_out",
            "face_reduction_pct",
            "bytes_in_mb",
            "bytes_out_mb",
            "build_ms",
            "backend",
            "center_rel",
            "extent_rel",
            "area_rel",
        }})
    df = pd.DataFrame.from_records(rows)
    out_path = os.path.join(output_dir, f"segments_reduced_{rank}.csv")
    df.to_csv(out_path, index=False)
    return out_path


def _render_report(records: List[Dict[str, object]], report_dir: Optional[str], num_visualize: int, resolution: int) -> Optional[str]:
    if not report_dir or num_visualize <= 0 or len(records) == 0:
        return None
    ranked = sorted(records, key=lambda row: (row["faces_in"], row["build_ms"]), reverse=True)
    rows = ranked[:num_visualize]
    os.makedirs(report_dir, exist_ok=True)
    out_path = os.path.join(report_dir, "segments_v2_overview.png")
    _make_overview(rows, out_path, resolution=resolution)
    pd.DataFrame.from_records([
        {
            "dataset": row["dataset"],
            "sha256": row["sha256"],
            "faces_in": row["faces_in"],
            "faces_out": row["faces_out"],
            "face_reduction_pct": row["face_reduction_pct"],
            "labels_in": row["labels_in"],
            "labels_out": row["labels_out"],
            "missing_labels": row["missing_labels"],
            "exact_labels": row["exact_labels"],
            "bytes_in_mb": row["bytes_in_mb"],
            "bytes_out_mb": row["bytes_out_mb"],
            "build_ms": row["build_ms"],
            "backend": row["backend"],
            "center_rel": row["center_rel"],
            "extent_rel": row["extent_rel"],
            "area_rel": row["area_rel"],
            "segmented_v2_available": row["segmented_v2_available"],
            "segmented_v2_reason": row["segmented_v2_reason"],
        }
        for row in rows
    ]).to_csv(os.path.join(report_dir, "segments_v2_overview.csv"), index=False)
    return out_path


if __name__ == "__main__":
    dataset_name = None
    if len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
        dataset_name = sys.argv[1]
        dataset_utils = importlib.import_module(f"datasets.{dataset_name}")
    else:
        dataset_utils = None

    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--instances", type=str, default=None)
    parser.add_argument("--max_faces", type=int, default=50000)
    parser.add_argument("--prefilter_max_faces", type=int, default=250000)
    parser.add_argument("--min_faces_per_label", type=int, default=16)
    parser.add_argument("--hard_min_faces_per_label", type=int, default=4)
    parser.add_argument("--backend", type=str, default="auto", choices=["auto", "open3d", "trimesh"])
    parser.add_argument("--backend_benchmark_samples", type=int, default=6)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip_existing", action="store_true")
    parser.add_argument("--report_dir", type=str, default=None)
    parser.add_argument("--num_visualize", type=int, default=8)
    parser.add_argument("--resolution", type=int, default=192)
    parser.add_argument("--progress_log_every", type=int, default=100)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world_size", type=int, default=1)
    parser.add_argument("--max_workers", type=int, default=max(1, os.cpu_count() or 1))
    parser.add_argument("--segmented_v2_subdir", type=str, default="segments_v2")
    parser.add_argument("--max_center_rel_error", type=float, default=0.01)
    parser.add_argument("--max_extent_rel_error", type=float, default=0.02)
    parser.add_argument("--max_area_rel_error", type=float, default=0.10)
    if dataset_utils is not None:
        dataset_utils.add_args(parser)

    argv = sys.argv[2:] if dataset_name is not None else sys.argv[1:]
    opt = edict(vars(parser.parse_args(argv)))
    opt.dataset_name = dataset_name

    metadata = _load_metadata(opt.output_dir)
    metadata_by_sha: Dict[str, pd.Series] = {}
    if metadata is not None and "sha256" in metadata.columns:
        metadata_by_sha = {str(row["sha256"]): row for _, row in metadata.iterrows()}

    instances = _select_instances(opt.output_dir, metadata, opt.instances, opt.rank, opt.world_size)
    print(f"[segments_v2] selected {len(instances)} instances")
    chosen_backend = _pick_backend(instances, opt, metadata_by_sha)

    records: List[Dict[str, object]] = []
    t_start = time.perf_counter()
    completed = 0

    def _worker(instance: str) -> Optional[Dict[str, object]]:
        return _process_instance(instance, opt, metadata_by_sha.get(instance), backend_override=chosen_backend)

    with ThreadPoolExecutor(max_workers=opt.max_workers) as executor, tqdm(total=len(instances), desc="Reducing segmented meshes", dynamic_ncols=True, mininterval=1.0) as pbar:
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
                print(
                    f"[segments_v2] {completed}/{len(instances)} done | "
                    f"elapsed={elapsed/60.0:.1f}m | rate={rate:.2f} obj/s | eta={eta_s/60.0:.1f}m",
                    flush=True,
                )

    csv_path = _write_records(records, opt.output_dir, opt.rank)
    print(f"[segments_v2] wrote records to {csv_path}")
    report_path = _render_report(records, opt.report_dir, opt.num_visualize, opt.resolution)
    if report_path is not None:
        print(f"[segments_v2] wrote overview to {report_path}")
