
"""Software-rendered inspection panels for Arbor outputs."""

from __future__ import annotations

import math
from pathlib import Path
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


def _rotation_matrix(yaw_deg: float, pitch_deg: float) -> np.ndarray:
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    rot_y = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float32)
    rot_x = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float32)
    return rot_x @ rot_y


VIEW_ROTATIONS = (
    _rotation_matrix(35.0, 20.0),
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


def _mesh_points(mesh: o3d.geometry.TriangleMesh, *, sample_count: int, color: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if mesh_empty(mesh):
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)
    sample_count = int(max(1, sample_count))
    if mesh.has_triangles():
        try:
            cloud = mesh.sample_points_uniformly(number_of_points=sample_count)
            points = np.asarray(cloud.points, dtype=np.float32)
            if cloud.has_colors() and len(cloud.colors) == len(cloud.points):
                colors = np.asarray(cloud.colors, dtype=np.float32)
            else:
                colors = np.repeat(color[None, :], points.shape[0], axis=0)
            return points, colors
        except Exception:
            pass
    points = np.asarray(mesh.vertices, dtype=np.float32)
    if points.shape[0] > sample_count:
        rng = np.random.default_rng(0)
        points = points[rng.choice(points.shape[0], size=sample_count, replace=False)]
    colors = np.repeat(color[None, :], points.shape[0], axis=0)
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
    bounds = bounds or _resolve_bounds(points)
    normalized = _normalize(points.astype(np.float32, copy=False), bounds)
    colors_u8 = np.clip(colors * 255.0, 0, 255).astype(np.uint8)
    tiles: list[np.ndarray] = []
    for rotation in rotations:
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
        tiles.append(canvas)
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
    canvas.paste(image, (0, header_h))
    return np.asarray(canvas, dtype=np.uint8)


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
    lines = ["Metric summary"]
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
    lines.append("Colors: hull satisfied green, hull missing blue, avoidance red, touch yellow, neutral prediction gray.")
    return make_text_panel(lines, width=width, height=height)


def render_evaluation_panel(
    *,
    prediction_mesh: o3d.geometry.TriangleMesh,
    eval_result: ConstraintEvaluation,
    output_path: str | Path,
    title: str = "Arbor condition evaluation",
    tile_resolution: int = 256,
    mesh_sample_count: int = 60000,
) -> Path:
    pred_points, pred_colors = _mesh_points(prediction_mesh, sample_count=mesh_sample_count, color=PRED_COLOR)
    constraint_points, constraint_colors = _constraint_clouds(eval_result.targets, sample_count=mesh_sample_count)
    all_points, _ = _combine_clouds(((pred_points, pred_colors), (constraint_points, constraint_colors)))
    bounds = (np.array([-0.55, -0.55, -0.55], dtype=np.float32), np.array([0.55, 0.55, 0.55], dtype=np.float32))
    if all_points.size:
        bounds = _resolve_bounds(all_points)

    pred_panel = render_point_cloud_panel(pred_points, pred_colors, tile_resolution=tile_resolution, point_size=1, bounds=bounds)
    constraints_panel = render_point_cloud_panel(constraint_points, constraint_colors, tile_resolution=tile_resolution, point_size=1, bounds=bounds)
    overlay_points, overlay_colors = _combine_clouds(((constraint_points, constraint_colors), (pred_points, pred_colors)))
    overlay_panel = render_point_cloud_panel(overlay_points, overlay_colors, tile_resolution=tile_resolution, point_size=1, bounds=bounds)
    hull_points, hull_colors = _voxel_overlap_cloud(eval_result.pred_surface, eval_result.targets.hull_surface)
    hull_panel = render_point_cloud_panel(hull_points, hull_colors, tile_resolution=tile_resolution, point_size=2, bounds=bounds)
    condition_points, condition_colors = _condition_cloud(eval_result)
    condition_panel = render_point_cloud_panel(condition_points, condition_colors, tile_resolution=tile_resolution, point_size=2, bounds=bounds)
    metrics_panel = make_metrics_panel(eval_result.metrics, width=tile_resolution * 2, height=tile_resolution * 2)

    panel = assemble_panel_rows(
        title,
        rows=(
            (("Prediction mesh", pred_panel), ("Constraint meshes", constraints_panel), ("Prediction + constraints", overlay_panel)),
            (("Hull voxel overlap", hull_panel), ("Condition obedience", condition_panel), ("Metrics", metrics_panel)),
        ),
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
) -> Path:
    pred_points, pred_colors = _mesh_points(prediction_mesh, sample_count=mesh_sample_count, color=PRED_COLOR)
    constraint_points, constraint_colors = _constraint_clouds(eval_result.targets, sample_count=mesh_sample_count)
    condition_points, condition_colors = _condition_cloud(eval_result)
    points, colors = _combine_clouds(((constraint_points, constraint_colors), (pred_points, pred_colors), (condition_points, condition_colors)))
    bounds = _resolve_bounds(points)
    frames = []
    for index in range(int(num_frames)):
        yaw = 360.0 * float(index) / float(max(1, num_frames))
        rotation = (_rotation_matrix(yaw, 18.0),)
        frame = render_point_cloud_panel(points, colors, tile_resolution=frame_resolution, point_size=1, bounds=bounds, rotations=rotation)
        frames.append(frame[:frame_resolution, :frame_resolution])
    return save_gif(frames, output_path)
