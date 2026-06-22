
"""Software-rendered inspection panels for Arbor outputs."""

from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Mapping, Sequence

import numpy as np
import open3d as o3d
import torch
from PIL import Image, ImageDraw, ImageFont

from .metrics import ConstraintEvaluation, ConstraintTargets, mesh_empty

HULL_COLOR = np.array([0.34, 0.95, 0.32], dtype=np.float32)
HULL_MISSING_COLOR = np.array([0.22, 0.62, 1.00], dtype=np.float32)
AVOIDANCE_COLOR = np.array([0.92, 0.18, 0.18], dtype=np.float32)
TOUCH_COLOR = np.array([0.98, 0.72, 0.12], dtype=np.float32)
PRED_COLOR = np.array([0.72, 0.72, 0.72], dtype=np.float32)
BASE_COLOR = np.array([0.24, 0.24, 0.24], dtype=np.float32)
LANCZOS = getattr(getattr(Image, "Resampling", Image), "LANCZOS")
RASTER_SNAPSHOT_VIEWS: tuple[dict[str, float], ...] = (
    {"yaw_deg": -16.0, "pitch_deg": 20.0},
    {"yaw_deg": 74.0, "pitch_deg": 20.0},
    {"yaw_deg": 164.0, "pitch_deg": 20.0},
    {"yaw_deg": 254.0, "pitch_deg": 20.0},
)


def _rotation_matrix(yaw_deg: float, pitch_deg: float) -> np.ndarray:
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    rot_y = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float32)
    rot_x = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float32)
    return rot_x @ rot_y


DEFAULT_VIEW_ROTATION = _rotation_matrix(35.0, 20.0)
VIEW_ROTATIONS = (
    DEFAULT_VIEW_ROTATION,
    _rotation_matrix(145.0, 20.0),
    _rotation_matrix(-35.0, -20.0),
    _rotation_matrix(-145.0, -20.0),
)


def _load_font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size=max(10, int(size)))
    except Exception:
        return ImageFont.load_default()


def _blank_rgba(height: int, width: int, color: tuple[int, int, int, int] = (10, 10, 10, 255)) -> np.ndarray:
    out = np.zeros((height, width, 4), dtype=np.uint8)
    out[:] = np.asarray(color, dtype=np.uint8)
    return out


def _ensure_rgba(panel: np.ndarray) -> np.ndarray:
    if panel.ndim != 3:
        raise ValueError(f"Expected image with 3 dims, got shape={panel.shape}")
    if panel.shape[2] == 4:
        return panel.astype(np.uint8)
    if panel.shape[2] == 3:
        alpha = np.full(panel.shape[:2] + (1,), 255, dtype=np.uint8)
        return np.concatenate([panel.astype(np.uint8), alpha], axis=2)
    raise ValueError(f"Unsupported channel count: {panel.shape[2]}")


def _wrap_lines(draw: ImageDraw.ImageDraw, text: str, width: int, margin: int, font: ImageFont.ImageFont) -> list[str]:
    max_width = max(40, width - margin * 2)
    wrapped: list[str] = []
    for raw_line in str(text).splitlines() or [""]:
        words = raw_line.split()
        if not words:
            wrapped.append("")
            continue
        current = words[0]
        for word in words[1:]:
            candidate = f"{current} {word}"
            bbox = draw.textbbox((0, 0), candidate, font=font)
            if bbox[2] - bbox[0] <= max_width:
                current = candidate
            else:
                wrapped.append(current)
                current = word
        wrapped.append(current)
    return wrapped


def make_text_panel(lines: Sequence[str], width: int = 512, height: int = 512) -> np.ndarray:
    image = Image.fromarray(_blank_rgba(height, width, (18, 18, 18, 255)))
    draw = ImageDraw.Draw(image)
    font = _load_font(max(12, min(24, width // 25)))
    line_height = max(18, int(getattr(font, "size", 12) * 1.35))
    y = 16
    for line in lines:
        for wrapped in _wrap_lines(draw, line, width=width, margin=16, font=font):
            draw.text((16, y), wrapped, fill=(235, 235, 235, 255), font=font)
            y += line_height
            if y > height - 20:
                return np.asarray(image, dtype=np.uint8)
        y += 4
    return np.asarray(image, dtype=np.uint8)


def save_image(panel: np.ndarray, output_path: str | Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(_ensure_rgba(panel)).save(output_path)
    return output_path


def save_gif(frames: Sequence[np.ndarray], output_path: str | Path, *, duration_ms: int = 60) -> Path:
    if not frames:
        raise ValueError("save_gif requires at least one frame")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pil_frames = [Image.fromarray(_ensure_rgba(frame)) for frame in frames]
    pil_frames[0].save(output_path, save_all=True, append_images=pil_frames[1:], duration=int(duration_ms), loop=0)
    return output_path


def _normal_colors(normals: np.ndarray, fallback_count: int) -> np.ndarray:
    if normals.size == 0 or normals.shape[0] != fallback_count:
        return np.full((fallback_count, 3), PRED_COLOR, dtype=np.float32)
    return np.clip((normals.astype(np.float32) + 1.0) * 0.5, 0.0, 1.0)


def _mesh_points(
    mesh: o3d.geometry.TriangleMesh,
    *,
    sample_count: int,
    color: np.ndarray,
    normal_colors: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    if mesh_empty(mesh):
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)
    sample_count = int(max(1, sample_count))
    if mesh.has_triangles():
        try:
            cloud = mesh.sample_points_uniformly(number_of_points=sample_count, use_triangle_normal=normal_colors)
            points = np.asarray(cloud.points, dtype=np.float32)
            if normal_colors:
                return points, _normal_colors(np.asarray(cloud.normals, dtype=np.float32), points.shape[0])
            if cloud.has_colors() and len(cloud.colors) == len(cloud.points):
                colors = np.asarray(cloud.colors, dtype=np.float32)
            else:
                colors = np.repeat(color[None, :], points.shape[0], axis=0)
            return points, colors
        except TypeError:
            try:
                cloud = mesh.sample_points_uniformly(number_of_points=sample_count)
                points = np.asarray(cloud.points, dtype=np.float32)
                if normal_colors:
                    cloud.estimate_normals()
                    return points, _normal_colors(np.asarray(cloud.normals, dtype=np.float32), points.shape[0])
                colors = np.repeat(color[None, :], points.shape[0], axis=0)
                return points, colors
            except Exception:
                pass
        except Exception:
            pass
    mesh_copy = o3d.geometry.TriangleMesh(mesh)
    if normal_colors and (not mesh_copy.has_vertex_normals() or len(mesh_copy.vertex_normals) != len(mesh_copy.vertices)):
        mesh_copy.compute_vertex_normals()
    points = np.asarray(mesh_copy.vertices, dtype=np.float32)
    normals = np.asarray(mesh_copy.vertex_normals, dtype=np.float32) if normal_colors and mesh_copy.has_vertex_normals() else np.zeros((0, 3), dtype=np.float32)
    if points.shape[0] > sample_count:
        rng = np.random.default_rng(0)
        keep = rng.choice(points.shape[0], size=sample_count, replace=False)
        points = points[keep]
        if normals.shape[0] >= keep.max(initial=0) + 1:
            normals = normals[keep]
    colors = _normal_colors(normals, points.shape[0]) if normal_colors else np.repeat(color[None, :], points.shape[0], axis=0)
    return points, colors


def _voxel_points(mask: torch.Tensor | None) -> np.ndarray:
    if mask is None:
        return np.zeros((0, 3), dtype=np.float32)
    mask_np = mask.detach().cpu().numpy().astype(bool, copy=False)
    if mask_np.ndim != 3 or not np.any(mask_np):
        return np.zeros((0, 3), dtype=np.float32)
    resolution = int(mask_np.shape[0])
    coords = np.argwhere(mask_np).astype(np.float32)
    return (coords + 0.5) / float(resolution) - 0.5


def _resolve_bounds(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if points.size == 0:
        return np.array([-0.5, -0.5, -0.5], dtype=np.float32), np.array([0.5, 0.5, 0.5], dtype=np.float32)
    mins = points.min(axis=0).astype(np.float32)
    maxs = points.max(axis=0).astype(np.float32)
    center = (mins + maxs) * 0.5
    extent = max(float(np.max(maxs - mins)), 1.0)
    half = np.array([extent * 0.55, extent * 0.55, extent * 0.55], dtype=np.float32)
    return center - half, center + half


def _normalize(points: np.ndarray, bounds: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    mins, maxs = bounds
    center = (mins + maxs) * 0.5
    scale = max(float(np.max(maxs - mins)), 1e-6)
    return (points - center[None, :]) / scale


def _to_visual_axes(points: np.ndarray) -> np.ndarray:
    if points.size == 0:
        return points.astype(np.float32, copy=False)
    # Arbor/TRELLIS assets are z-up. The software camera treats Y as up.
    visual = points.astype(np.float32, copy=False)[:, [0, 2, 1]].copy()
    visual[:, 2] *= -1.0
    return visual


def _render_projected_points(
    points: np.ndarray,
    colors: np.ndarray,
    *,
    tile_resolution: int,
    point_size: int,
    bounds: tuple[np.ndarray, np.ndarray],
    rotation: np.ndarray,
) -> np.ndarray:
    normalized = _normalize(_to_visual_axes(points), bounds)
    colors_u8 = np.clip(colors * 255.0, 0, 255).astype(np.uint8)
    rotated = normalized @ rotation.T
    xs = ((rotated[:, 0] + 0.5) * (tile_resolution - 1)).astype(np.int32)
    ys = ((0.5 - rotated[:, 1]) * (tile_resolution - 1)).astype(np.int32)
    zs = rotated[:, 2]
    canvas = _blank_rgba(tile_resolution, tile_resolution, (10, 10, 10, 255))
    depth = np.full((tile_resolution, tile_resolution), np.inf, dtype=np.float32)
    for index in np.argsort(zs).tolist():
        x = int(np.clip(xs[index], 0, tile_resolution - 1))
        y = int(np.clip(ys[index], 0, tile_resolution - 1))
        z = float(zs[index])
        for yy in range(max(0, y - point_size), min(tile_resolution, y + point_size + 1)):
            for xx in range(max(0, x - point_size), min(tile_resolution, x + point_size + 1)):
                if z <= depth[yy, xx]:
                    depth[yy, xx] = z
                    canvas[yy, xx, :3] = colors_u8[index]
    return canvas


def render_point_cloud_view(
    points: np.ndarray,
    colors: np.ndarray,
    *,
    tile_resolution: int = 384,
    point_size: int = 1,
    bounds: tuple[np.ndarray, np.ndarray] | None = None,
    rotation: np.ndarray = DEFAULT_VIEW_ROTATION,
) -> np.ndarray:
    tile_resolution = int(tile_resolution)
    if points.size == 0:
        return _blank_rgba(tile_resolution, tile_resolution, (10, 10, 10, 255))
    visual_bounds = bounds or _resolve_bounds(_to_visual_axes(points))
    return _render_projected_points(
        points,
        colors,
        tile_resolution=tile_resolution,
        point_size=point_size,
        bounds=visual_bounds,
        rotation=rotation,
    )


def render_point_cloud_panel(
    points: np.ndarray,
    colors: np.ndarray,
    *,
    tile_resolution: int = 256,
    point_size: int = 1,
    bounds: tuple[np.ndarray, np.ndarray] | None = None,
    rotations: Sequence[np.ndarray] = VIEW_ROTATIONS,
) -> np.ndarray:
    tile_resolution = int(tile_resolution)
    if points.size == 0:
        return _blank_rgba(tile_resolution * 2, tile_resolution * 2, (10, 10, 10, 255))
    bounds = bounds or _resolve_bounds(_to_visual_axes(points))
    tiles: list[np.ndarray] = []
    for rotation in rotations:
        tiles.append(
            _render_projected_points(
                points,
                colors,
                tile_resolution=tile_resolution,
                point_size=point_size,
                bounds=bounds,
                rotation=rotation,
            )
        )
    out = _blank_rgba(tile_resolution * 2, tile_resolution * 2, (10, 10, 10, 255))
    for tile_index, tile in enumerate(tiles[:4]):
        row = tile_index // 2
        col = tile_index % 2
        out[row * tile_resolution:(row + 1) * tile_resolution, col * tile_resolution:(col + 1) * tile_resolution] = tile
    return out


def _make_labeled_tile(label: str, panel: np.ndarray, target_size: tuple[int, int], header_h: int = 32) -> np.ndarray:
    target_w, target_h = target_size
    canvas = Image.fromarray(_blank_rgba(target_h + header_h, target_w, (10, 10, 10, 255)))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, target_w, header_h), fill=(24, 24, 24, 255))
    font = _load_font(max(11, header_h // 2))
    draw.text((10, max(4, (header_h - int(getattr(font, "size", 12))) // 2)), label, fill=(235, 235, 235, 255), font=font)
    image = Image.fromarray(_ensure_rgba(panel)).resize((target_w, target_h))
    canvas.alpha_composite(image, dest=(0, header_h))
    return np.asarray(canvas, dtype=np.uint8)


def _make_four_view_grid(frames: Sequence[np.ndarray], *, tile_resolution: int) -> np.ndarray:
    tile_resolution = int(tile_resolution)
    sub_size = max(1, tile_resolution // 2)
    grid = _blank_rgba(sub_size * 2, sub_size * 2, (10, 10, 10, 255))
    for index, frame in enumerate(tuple(frames)[:4]):
        row = index // 2
        col = index % 2
        image = Image.fromarray(_ensure_rgba(frame)).resize((sub_size, sub_size), LANCZOS)
        grid[row * sub_size:(row + 1) * sub_size, col * sub_size:(col + 1) * sub_size] = np.asarray(image, dtype=np.uint8)
    if grid.shape[0] == tile_resolution and grid.shape[1] == tile_resolution:
        return grid
    return np.asarray(Image.fromarray(grid).resize((tile_resolution, tile_resolution), LANCZOS), dtype=np.uint8)


def assemble_panel_rows(title: str, rows: Sequence[Sequence[tuple[str, np.ndarray]]], *, margin: int = 10, header_h: int = 32, title_h: int = 38) -> np.ndarray:
    flat = [(label, panel) for row in rows for label, panel in row]
    if not flat:
        raise ValueError("assemble_panel_rows requires at least one panel")
    target_h = max(panel.shape[0] for _, panel in flat)
    target_w = max(panel.shape[1] for _, panel in flat)
    row_widths = [len(row) * target_w + max(0, len(row) - 1) * margin for row in rows if row]
    canvas_w = max(row_widths, default=target_w) + margin * 2
    canvas_h = title_h + margin + sum((target_h + header_h + margin) for row in rows if row)
    canvas = Image.fromarray(_blank_rgba(canvas_h, canvas_w, (8, 8, 8, 255)))
    draw = ImageDraw.Draw(canvas)
    title_font = _load_font(max(14, title_h // 2))
    draw.text((margin, 8), title, fill=(240, 240, 240, 255), font=title_font)
    y = title_h + margin
    for row in rows:
        x = margin
        for label, panel in row:
            tile = Image.fromarray(_make_labeled_tile(label, panel, (target_w, target_h), header_h=header_h))
            canvas.paste(tile, (x, y))
            x += target_w + margin
        if row:
            y += target_h + header_h + margin
    return np.asarray(canvas, dtype=np.uint8)


def _combine_clouds(parts: Sequence[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    points = [p for p, _ in parts if p.size]
    colors = [c for p, c in parts if p.size]
    if not points:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)
    return np.vstack(points).astype(np.float32), np.vstack(colors).astype(np.float32)


def _constraint_clouds(targets: ConstraintTargets, *, sample_count: int) -> tuple[np.ndarray, np.ndarray]:
    hull_points, hull_colors = _mesh_points(targets.hull_mesh, sample_count=sample_count, color=HULL_COLOR)
    avoid_points, avoid_colors = _mesh_points(targets.avoidance_mesh, sample_count=sample_count // 2, color=AVOIDANCE_COLOR)
    touch_points, touch_colors = _mesh_points(targets.touchable_mesh, sample_count=sample_count // 2, color=TOUCH_COLOR)
    return _combine_clouds(((hull_points, hull_colors), (avoid_points, avoid_colors), (touch_points, touch_colors)))


def _voxel_overlap_cloud(pred: torch.Tensor, target: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    pred = pred.bool()
    target = target.bool()
    true_positive = pred & target
    false_negative = (~pred) & target
    false_positive = pred & (~target)
    parts = []
    for mask, color in (
        (true_positive, HULL_COLOR),
        (false_negative, HULL_MISSING_COLOR),
        (false_positive, np.array([0.52, 0.52, 0.52], dtype=np.float32)),
    ):
        points = _voxel_points(mask)
        colors = np.repeat(color[None, :], points.shape[0], axis=0)
        parts.append((points, colors))
    return _combine_clouds(parts)


def _condition_cloud(eval_result: ConstraintEvaluation) -> tuple[np.ndarray, np.ndarray]:
    pred = eval_result.pred_volume.bool()
    hull_surface = eval_result.targets.hull_surface.bool()
    avoidance = eval_result.targets.avoidance_volume.bool()
    touch = eval_result.targets.touchable_surface.bool()
    forbidden = eval_result.targets.touchable_forbidden_volume.bool()
    base = pred & (~hull_surface) & (~avoidance) & (~touch) & (~forbidden)
    hull_hit = pred & hull_surface
    hull_missing = hull_surface & (~pred)
    avoid_hit = pred & avoidance
    touch_hit = pred & touch
    forbidden_hit = pred & forbidden
    parts = []
    for mask, color in (
        (base, BASE_COLOR),
        (hull_hit, HULL_COLOR),
        (hull_missing, HULL_MISSING_COLOR),
        (avoid_hit, AVOIDANCE_COLOR),
        (touch_hit, TOUCH_COLOR),
        (forbidden_hit, np.array([0.88, 0.22, 0.88], dtype=np.float32)),
    ):
        points = _voxel_points(mask)
        colors = np.repeat(color[None, :], points.shape[0], axis=0)
        parts.append((points, colors))
    return _combine_clouds(parts)


def _metric_line(metrics: Mapping[str, object], section: str, key: str, label: str | None = None) -> str | None:
    group = metrics.get(section)
    if not isinstance(group, Mapping) or key not in group:
        return None
    value = group[key]
    if not isinstance(value, (int, float)):
        return None
    return f"{label or section + '.' + key}: {float(value):.4f}"


def make_metrics_panel(metrics: Mapping[str, object], *, width: int, height: int) -> np.ndarray:
    lines: list[str] = []
    for section, key, label in (
        ("hull_surface", "iou", "Hull surface IoU"),
        ("hull_surface", "recall", "Hull surface recall"),
        ("hull_surface", "precision", "Hull surface precision"),
        ("hull_volume", "iou", "Hull volume IoU"),
        ("avoidance", "violation_rate", "Avoidance violation rate"),
        ("avoidance", "clean_rate", "Avoidance clean rate"),
        ("touchable", "touch_rate", "Touchable touch rate"),
        ("touchable", "contact_score", "Touchable contact score"),
        ("source_mesh", "fscore", "Reference mesh F-score"),
        ("source_mesh", "chamfer_l1", "Reference chamfer L1"),
    ):
        line = _metric_line(metrics, section, key, label)
        if line:
            lines.append(line)
    lines.append("")
    lines.append("Green: satisfied hull")
    lines.append("Blue: missing hull")
    lines.append("Red: avoidance violation")
    lines.append("Yellow: touch contact")
    return make_text_panel(lines, width=width, height=height)


_CUBE_CORNERS = np.asarray(
    [
        [0, 0, 0],
        [1, 0, 0],
        [1, 1, 0],
        [0, 1, 0],
        [0, 0, 1],
        [1, 0, 1],
        [1, 1, 1],
        [0, 1, 1],
    ],
    dtype=np.float32,
)
_CUBE_TRIANGLES = np.asarray(
    [
        [0, 1, 2],
        [0, 2, 3],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [1, 2, 6],
        [1, 6, 5],
        [2, 3, 7],
        [2, 7, 6],
        [3, 0, 4],
        [3, 4, 7],
    ],
    dtype=np.int32,
)


def _copy_mesh(mesh: o3d.geometry.TriangleMesh) -> o3d.geometry.TriangleMesh:
    copied = o3d.geometry.TriangleMesh(mesh)
    if copied.has_triangles():
        copied.compute_vertex_normals()
    return copied


def _paint_mesh(mesh: o3d.geometry.TriangleMesh, color: np.ndarray) -> o3d.geometry.TriangleMesh:
    painted = _copy_mesh(mesh)
    if not mesh_empty(painted):
        painted.paint_uniform_color(np.asarray(color, dtype=np.float64).tolist())
    return painted


def _merge_meshes_with_colors(meshes: Sequence[o3d.geometry.TriangleMesh]) -> o3d.geometry.TriangleMesh:
    vertices: list[np.ndarray] = []
    triangles: list[np.ndarray] = []
    colors: list[np.ndarray] = []
    vertex_offset = 0
    for mesh in meshes:
        if mesh_empty(mesh):
            continue
        mesh_vertices = np.asarray(mesh.vertices, dtype=np.float64)
        mesh_triangles = np.asarray(mesh.triangles, dtype=np.int32)
        vertices.append(mesh_vertices)
        triangles.append(mesh_triangles + vertex_offset)
        if mesh.has_vertex_colors() and len(mesh.vertex_colors) == len(mesh.vertices):
            mesh_colors = np.asarray(mesh.vertex_colors, dtype=np.float64)
        else:
            mesh_colors = np.full((mesh_vertices.shape[0], 3), 0.7, dtype=np.float64)
        colors.append(mesh_colors)
        vertex_offset += mesh_vertices.shape[0]
    merged = o3d.geometry.TriangleMesh()
    if not vertices:
        return merged
    merged.vertices = o3d.utility.Vector3dVector(np.vstack(vertices))
    merged.triangles = o3d.utility.Vector3iVector(np.vstack(triangles))
    merged.vertex_colors = o3d.utility.Vector3dVector(np.clip(np.vstack(colors), 0.0, 1.0))
    merged.compute_vertex_normals()
    return merged


def _mask_to_colored_mesh(mask: torch.Tensor, color: np.ndarray) -> o3d.geometry.TriangleMesh:
    mask = mask.bool()
    coords = torch.argwhere(mask)
    mesh = o3d.geometry.TriangleMesh()
    if coords.numel() == 0:
        return mesh
    coords_np = coords.detach().cpu().numpy().astype(np.float32)
    resolution = int(mask.shape[-1])
    voxel_size = 1.0 / float(resolution)
    vertices: list[np.ndarray] = []
    triangles: list[np.ndarray] = []
    vertex_colors: list[np.ndarray] = []
    mesh_color = np.asarray(color, dtype=np.float32).reshape(1, 3)
    for index, coord in enumerate(coords_np):
        min_corner = coord * voxel_size - 0.5
        cube = min_corner[None, :] + _CUBE_CORNERS * voxel_size
        vertices.append(cube)
        triangles.append(_CUBE_TRIANGLES + index * 8)
        vertex_colors.append(np.repeat(mesh_color, 8, axis=0))
    mesh.vertices = o3d.utility.Vector3dVector(np.vstack(vertices).astype(np.float64))
    mesh.triangles = o3d.utility.Vector3iVector(np.vstack(triangles).astype(np.int32))
    mesh.vertex_colors = o3d.utility.Vector3dVector(np.clip(np.vstack(vertex_colors), 0.0, 1.0).astype(np.float64))
    mesh.compute_vertex_normals()
    return mesh


def _constraint_signal_mesh(targets: ConstraintTargets) -> o3d.geometry.TriangleMesh:
    parts = [
        _paint_mesh(targets.hull_mesh, HULL_COLOR),
        _paint_mesh(targets.avoidance_mesh, AVOIDANCE_COLOR),
        _paint_mesh(targets.touchable_mesh, TOUCH_COLOR),
        _paint_mesh(targets.touchable_forbidden_mesh, np.array([0.88, 0.22, 0.88], dtype=np.float32)),
    ]
    return _merge_meshes_with_colors(parts)


def _face_sample_points(mesh: o3d.geometry.TriangleMesh) -> np.ndarray:
    triangles = np.asarray(mesh.triangles, dtype=np.int64)
    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    if triangles.size == 0 or vertices.size == 0:
        return np.zeros((0, 0, 3), dtype=np.float32)
    tri = vertices[triangles]
    centroids = tri.mean(axis=1, keepdims=True)
    return np.concatenate([tri, centroids], axis=1).astype(np.float32, copy=False)


def _points_inside_mask(points: np.ndarray, mask: torch.Tensor | None, *, dilate: int = 0) -> np.ndarray:
    if points.size == 0:
        return np.zeros((points.shape[0],), dtype=bool)
    if mask is None:
        return np.zeros((points.shape[0],), dtype=bool)
    mask_bool = mask.to(dtype=torch.bool)
    if dilate > 0 and bool(torch.any(mask_bool)):
        import torch.nn.functional as torch_f

        radius = int(dilate)
        mask_bool = torch_f.max_pool3d(
            mask_bool.float().unsqueeze(0).unsqueeze(0),
            kernel_size=radius * 2 + 1,
            stride=1,
            padding=radius,
        ).squeeze(0).squeeze(0) > 0
    volume = mask_bool.detach().cpu().numpy().astype(bool, copy=False)
    if volume.ndim != 3 or not np.any(volume):
        return np.zeros((points.shape[0],), dtype=bool)
    resolution = int(volume.shape[0])
    indices = np.floor((np.asarray(points, dtype=np.float32) + 0.5) * float(resolution)).astype(np.int64)
    valid = np.all((indices >= 0) & (indices < resolution), axis=1)
    hits = np.zeros((points.shape[0],), dtype=bool)
    if np.any(valid):
        valid_indices = indices[valid]
        hits[valid] = volume[valid_indices[:, 0], valid_indices[:, 1], valid_indices[:, 2]]
    return hits


def _face_hits_mask(mesh: o3d.geometry.TriangleMesh, mask: torch.Tensor | None, *, dilate: int = 0) -> np.ndarray:
    samples = _face_sample_points(mesh)
    if samples.size == 0:
        return np.zeros((len(mesh.triangles),), dtype=bool)
    hits = _points_inside_mask(samples.reshape(-1, 3), mask, dilate=dilate)
    return hits.reshape(samples.shape[0], samples.shape[1]).any(axis=1)


def _subset_mesh(mesh: o3d.geometry.TriangleMesh, face_mask: np.ndarray) -> o3d.geometry.TriangleMesh:
    triangles = np.asarray(mesh.triangles, dtype=np.int64)
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    if triangles.size == 0 or vertices.size == 0 or not np.any(face_mask):
        return o3d.geometry.TriangleMesh()
    selected = triangles[np.asarray(face_mask, dtype=bool)]
    used = np.unique(selected.reshape(-1))
    remap = -np.ones((vertices.shape[0],), dtype=np.int64)
    remap[used] = np.arange(used.shape[0], dtype=np.int64)
    out = o3d.geometry.TriangleMesh()
    out.vertices = o3d.utility.Vector3dVector(vertices[used])
    out.triangles = o3d.utility.Vector3iVector(remap[selected].astype(np.int32))
    out.remove_degenerate_triangles()
    out.remove_unreferenced_vertices()
    if out.has_triangles():
        out.compute_vertex_normals()
    return out


def _paint_mesh_face_categories(
    mesh: o3d.geometry.TriangleMesh,
    categories: np.ndarray,
    *,
    colors: Mapping[int, np.ndarray],
) -> o3d.geometry.TriangleMesh:
    triangles = np.asarray(mesh.triangles, dtype=np.int64)
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    if triangles.size == 0 or vertices.size == 0:
        return _copy_mesh(mesh)
    categories = np.asarray(categories, dtype=np.int64)
    if categories.shape[0] != triangles.shape[0]:
        raise ValueError(f"Expected one category per face, got {categories.shape[0]} for {triangles.shape[0]}")
    vertex_categories = np.zeros((vertices.shape[0],), dtype=np.int64)
    for category in sorted(colors):
        if category == 0:
            continue
        category_faces = triangles[categories == int(category)]
        if category_faces.size:
            vertex_categories[np.unique(category_faces.reshape(-1))] = int(category)
    palette = np.asarray([colors.get(int(category), colors[0]) for category in vertex_categories], dtype=np.float32)
    painted = o3d.geometry.TriangleMesh()
    painted.vertices = o3d.utility.Vector3dVector(vertices)
    painted.triangles = o3d.utility.Vector3iVector(triangles.astype(np.int32))
    painted.vertex_colors = o3d.utility.Vector3dVector(np.clip(palette, 0.0, 1.0).astype(np.float64))
    painted.compute_vertex_normals()
    return painted


def _condition_obedience_mesh(prediction_mesh: o3d.geometry.TriangleMesh, eval_result: ConstraintEvaluation) -> o3d.geometry.TriangleMesh:
    hull_hit = _face_hits_mask(prediction_mesh, eval_result.targets.hull_surface, dilate=1)
    touch_hit = _face_hits_mask(prediction_mesh, eval_result.targets.touchable_surface, dilate=1)
    avoid_hit = _face_hits_mask(prediction_mesh, eval_result.targets.avoidance_volume, dilate=0)
    forbidden_hit = _face_hits_mask(prediction_mesh, eval_result.targets.touchable_forbidden_volume, dilate=0)

    triangles = np.asarray(prediction_mesh.triangles, dtype=np.int64)
    categories = np.zeros((triangles.shape[0],), dtype=np.int64)
    categories[hull_hit] = 1
    categories[touch_hit] = 2
    categories[avoid_hit] = 3
    categories[forbidden_hit] = 4
    painted_prediction = _paint_mesh_face_categories(
        prediction_mesh,
        categories,
        colors={
            0: BASE_COLOR,
            1: HULL_COLOR,
            2: TOUCH_COLOR,
            3: AVOIDANCE_COLOR,
            4: np.array([0.88, 0.22, 0.88], dtype=np.float32),
        },
    )

    covered_hull = _face_hits_mask(eval_result.targets.hull_mesh, eval_result.pred_surface, dilate=1)
    missing_hull = _paint_mesh(_subset_mesh(eval_result.targets.hull_mesh, ~covered_hull), HULL_MISSING_COLOR)
    return _merge_meshes_with_colors([painted_prediction, missing_hull])


def _render_raster_panel_tiles(
    *,
    prediction_mesh: o3d.geometry.TriangleMesh,
    eval_result: ConstraintEvaluation,
    tile_resolution: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from .raster_renderer import render_mesh_rgba_views

    view_resolution = max(96, int(tile_resolution) // 2)
    pred_panel = _make_four_view_grid(
        render_mesh_rgba_views(
            prediction_mesh,
            resolution=view_resolution,
            mode="normal",
            views=RASTER_SNAPSHOT_VIEWS,
        ),
        tile_resolution=tile_resolution,
    )
    constraints_panel = _make_four_view_grid(
        render_mesh_rgba_views(
            _constraint_signal_mesh(eval_result.targets),
            resolution=view_resolution,
            mode="color",
            views=RASTER_SNAPSHOT_VIEWS,
        ),
        tile_resolution=tile_resolution,
    )
    condition_panel = _make_four_view_grid(
        render_mesh_rgba_views(
            _condition_obedience_mesh(prediction_mesh, eval_result),
            resolution=view_resolution,
            mode="color",
            views=RASTER_SNAPSHOT_VIEWS,
        ),
        tile_resolution=tile_resolution,
    )
    return pred_panel, constraints_panel, condition_panel


def _make_orbit_frame(tiles: Sequence[tuple[str, np.ndarray]], *, margin: int = 6, header_h: int = 26) -> np.ndarray:
    if not tiles:
        raise ValueError("_make_orbit_frame requires at least one tile")
    target_h = max(tile.shape[0] for _, tile in tiles)
    target_w = max(tile.shape[1] for _, tile in tiles)
    canvas = Image.fromarray(_blank_rgba(target_h + header_h + margin * 2, len(tiles) * target_w + (len(tiles) + 1) * margin, (8, 8, 8, 255)))
    x = margin
    for label, tile in tiles:
        labeled = Image.fromarray(_make_labeled_tile(label, tile, (target_w, target_h), header_h=header_h))
        canvas.alpha_composite(labeled, dest=(x, margin))
        x += target_w + margin
    return np.asarray(canvas, dtype=np.uint8)


def _render_raster_orbit_frames(
    *,
    prediction_mesh: o3d.geometry.TriangleMesh,
    eval_result: ConstraintEvaluation,
    frame_resolution: int,
    num_frames: int,
) -> list[np.ndarray]:
    from .raster_renderer import render_mesh_rgba_views

    views = tuple({"yaw_deg": -16.0 + 360.0 * index / float(max(1, num_frames)), "pitch_deg": 20.0} for index in range(int(num_frames)))
    constraint_mesh = _constraint_signal_mesh(eval_result.targets)
    condition_mesh = _condition_obedience_mesh(prediction_mesh, eval_result)
    pred_frames = render_mesh_rgba_views(prediction_mesh, resolution=frame_resolution, mode="normal", views=views)
    constraint_frames = render_mesh_rgba_views(constraint_mesh, resolution=frame_resolution, mode="color", views=views)
    condition_frames = render_mesh_rgba_views(condition_mesh, resolution=frame_resolution, mode="color", views=views)
    frames = []
    for pred_frame, constraint_frame, condition_frame in zip(pred_frames, constraint_frames, condition_frames):
        frames.append(
            _make_orbit_frame(
                (
                    ("Prediction Mesh (Normals)", pred_frame),
                    ("Constraint Mesh (Signal)", constraint_frame),
                    ("Condition Obedience", condition_frame),
                )
            )
        )
    return frames


def render_evaluation_panel(
    *,
    prediction_mesh: o3d.geometry.TriangleMesh,
    eval_result: ConstraintEvaluation,
    output_path: str | Path,
    title: str = "Arbor condition evaluation",
    tile_resolution: int = 512,
    mesh_sample_count: int = 60000,
) -> Path:
    try:
        pred_panel, constraints_panel, condition_panel = _render_raster_panel_tiles(
            prediction_mesh=prediction_mesh,
            eval_result=eval_result,
            tile_resolution=tile_resolution,
        )
    except Exception as exc:
        print(f"[arbor-evaluate] raster renderer unavailable, using point fallback: {exc}", file=sys.stderr)
        pred_points, pred_colors = _mesh_points(
            prediction_mesh,
            sample_count=mesh_sample_count,
            color=PRED_COLOR,
            normal_colors=True,
        )
        constraint_points, constraint_colors = _constraint_clouds(eval_result.targets, sample_count=mesh_sample_count)
        condition_points, condition_colors = _condition_cloud(eval_result)
        all_points, _ = _combine_clouds(((pred_points, pred_colors), (constraint_points, constraint_colors), (condition_points, condition_colors)))
        bounds = (np.array([-0.55, -0.55, -0.55], dtype=np.float32), np.array([0.55, 0.55, 0.55], dtype=np.float32))
        if all_points.size:
            bounds = _resolve_bounds(_to_visual_axes(all_points))
        pred_panel = render_point_cloud_view(pred_points, pred_colors, tile_resolution=tile_resolution, point_size=1, bounds=bounds)
        constraints_panel = render_point_cloud_view(constraint_points, constraint_colors, tile_resolution=tile_resolution, point_size=1, bounds=bounds)
        condition_panel = render_point_cloud_view(condition_points, condition_colors, tile_resolution=tile_resolution, point_size=2, bounds=bounds)
    metrics_panel = make_metrics_panel(eval_result.metrics, width=tile_resolution, height=tile_resolution)

    panel = assemble_panel_rows(
        title,
        rows=((
            ("Prediction Mesh (Normals)", pred_panel),
            ("Constraint Mesh (Signal)", constraints_panel),
            ("Condition Obedience", condition_panel),
            ("Metrics", metrics_panel),
        ),),
    )
    return save_image(panel, output_path)


def render_orbit_gif(
    *,
    prediction_mesh: o3d.geometry.TriangleMesh,
    eval_result: ConstraintEvaluation,
    output_path: str | Path,
    frame_resolution: int = 320,
    mesh_sample_count: int = 60000,
    num_frames: int = 24,
    duration_ms: int = 150,
) -> Path:
    try:
        frames = _render_raster_orbit_frames(
            prediction_mesh=prediction_mesh,
            eval_result=eval_result,
            frame_resolution=int(frame_resolution),
            num_frames=int(num_frames),
        )
        return save_gif(frames, output_path, duration_ms=int(duration_ms))
    except Exception as exc:
        print(f"[arbor-evaluate] raster GIF renderer unavailable, using point fallback: {exc}", file=sys.stderr)

    pred_points, pred_colors = _mesh_points(prediction_mesh, sample_count=mesh_sample_count, color=PRED_COLOR)
    constraint_points, constraint_colors = _constraint_clouds(eval_result.targets, sample_count=mesh_sample_count)
    condition_points, condition_colors = _condition_cloud(eval_result)
    points, colors = _combine_clouds(((constraint_points, constraint_colors), (pred_points, pred_colors), (condition_points, condition_colors)))
    bounds = _resolve_bounds(_to_visual_axes(points))
    frames = []
    for index in range(int(num_frames)):
        yaw = 360.0 * float(index) / float(max(1, num_frames))
        rotation = (_rotation_matrix(yaw, 18.0),)
        frame = render_point_cloud_panel(points, colors, tile_resolution=frame_resolution, point_size=1, bounds=bounds, rotations=rotation)
        frames.append(frame[:frame_resolution, :frame_resolution])
    return save_gif(frames, output_path, duration_ms=int(duration_ms))
