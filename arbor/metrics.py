
"""Public condition-following metrics for Arbor inference outputs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import open3d as o3d
import torch

CANONICAL_MIN = np.array([-0.5, -0.5, -0.5], dtype=np.float32)
CANONICAL_MAX = np.array([0.5, 0.5, 0.5], dtype=np.float32)


@dataclass(frozen=True)
class ConstraintTargets:
    hull_mesh: o3d.geometry.TriangleMesh
    avoidance_mesh: o3d.geometry.TriangleMesh
    touchable_mesh: o3d.geometry.TriangleMesh
    touchable_forbidden_mesh: o3d.geometry.TriangleMesh
    hull_surface: torch.Tensor
    hull_volume: torch.Tensor
    avoidance_surface: torch.Tensor
    avoidance_volume: torch.Tensor
    touchable_surface: torch.Tensor
    touchable_surface_components: tuple[torch.Tensor, ...]
    touchable_forbidden_volume: torch.Tensor


@dataclass(frozen=True)
class ConstraintEvaluation:
    metrics: dict[str, Any]
    pred_surface: torch.Tensor
    pred_volume: torch.Tensor
    targets: ConstraintTargets
    source_surface: torch.Tensor | None = None
    source_volume: torch.Tensor | None = None


def mesh_empty(mesh: o3d.geometry.TriangleMesh | None) -> bool:
    return mesh is None or (not mesh.has_vertices()) or (not mesh.has_triangles()) or len(mesh.triangles) == 0


def clean_mesh(mesh: o3d.geometry.TriangleMesh) -> o3d.geometry.TriangleMesh:
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_unreferenced_vertices()
    if mesh.has_triangles():
        mesh.compute_vertex_normals()
    return mesh


def load_mesh(path: str | Path) -> o3d.geometry.TriangleMesh:
    path = Path(path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Mesh path does not exist: {path}")
    mesh = o3d.io.read_triangle_mesh(str(path))
    if mesh_empty(mesh):
        raise ValueError(f"Mesh is empty or invalid: {path}")
    return clean_mesh(mesh)


def copy_mesh(mesh: o3d.geometry.TriangleMesh) -> o3d.geometry.TriangleMesh:
    return clean_mesh(o3d.geometry.TriangleMesh(mesh))


def merge_meshes(meshes: Sequence[o3d.geometry.TriangleMesh]) -> o3d.geometry.TriangleMesh:
    vertices: list[np.ndarray] = []
    triangles: list[np.ndarray] = []
    offset = 0
    for mesh in meshes:
        if mesh_empty(mesh):
            continue
        mesh_vertices = np.asarray(mesh.vertices, dtype=np.float64)
        mesh_triangles = np.asarray(mesh.triangles, dtype=np.int32)
        vertices.append(mesh_vertices)
        triangles.append(mesh_triangles + offset)
        offset += mesh_vertices.shape[0]
    merged = o3d.geometry.TriangleMesh()
    if not vertices:
        return merged
    merged.vertices = o3d.utility.Vector3dVector(np.vstack(vertices))
    merged.triangles = o3d.utility.Vector3iVector(np.vstack(triangles))
    return clean_mesh(merged)


def _load_meshes(paths_or_meshes: Sequence[str | Path | o3d.geometry.TriangleMesh]) -> list[o3d.geometry.TriangleMesh]:
    meshes: list[o3d.geometry.TriangleMesh] = []
    for item in paths_or_meshes:
        if isinstance(item, o3d.geometry.TriangleMesh):
            mesh = copy_mesh(item)
        else:
            mesh = load_mesh(item)
        if not mesh_empty(mesh):
            meshes.append(mesh)
    return meshes


def voxelize_mesh_surface(mesh: o3d.geometry.TriangleMesh, resolution: int) -> torch.Tensor:
    resolution = int(resolution)
    occ = torch.zeros((resolution, resolution, resolution), dtype=torch.bool)
    if mesh_empty(mesh):
        return occ
    voxel_size = 1.0 / float(resolution)
    voxel_grid = o3d.geometry.VoxelGrid.create_from_triangle_mesh_within_bounds(
        mesh,
        voxel_size=voxel_size,
        min_bound=CANONICAL_MIN.tolist(),
        max_bound=CANONICAL_MAX.tolist(),
    )
    voxels = voxel_grid.get_voxels()
    if len(voxels) == 0:
        return occ
    indices = np.asarray([voxel.grid_index for voxel in voxels], dtype=np.int64)
    indices = np.clip(indices, 0, resolution - 1)
    occ[indices[:, 0], indices[:, 1], indices[:, 2]] = True
    return occ


def voxelize_mesh_occupancy(mesh: o3d.geometry.TriangleMesh, resolution: int) -> torch.Tensor:
    resolution = int(resolution)
    occ = torch.zeros((resolution, resolution, resolution), dtype=torch.bool)
    if mesh_empty(mesh):
        return occ
    try:
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
        axis = (np.arange(resolution, dtype=np.float32) + 0.5) / float(resolution) - 0.5
        points = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
        occ_np = scene.compute_occupancy(o3d.core.Tensor(points, dtype=o3d.core.Dtype.Float32)).numpy()
        return torch.from_numpy(occ_np.reshape(resolution, resolution, resolution) > 0.5)
    except Exception:
        return voxelize_mesh_surface(mesh, resolution)


def _batch(mask: torch.Tensor) -> torch.Tensor:
    if mask.ndim == 3:
        return mask.unsqueeze(0)
    if mask.ndim == 4:
        return mask
    raise ValueError(f"Expected mask with shape [R,R,R] or [B,R,R,R], got {tuple(mask.shape)}")


def evaluate_binary_mask_metrics(pred_mask: torch.Tensor, target_mask: torch.Tensor) -> dict[str, float]:
    pred = _batch(pred_mask).to(dtype=torch.bool)
    target = _batch(target_mask).to(device=pred.device, dtype=torch.bool)
    inter = (pred & target).float().sum(dim=(1, 2, 3))
    pred_count = pred.float().sum(dim=(1, 2, 3))
    target_count = target.float().sum(dim=(1, 2, 3))
    union = (pred | target).float().sum(dim=(1, 2, 3))
    precision = inter / torch.clamp(pred_count, min=1.0)
    recall = inter / torch.clamp(target_count, min=1.0)
    f1 = 2.0 * precision * recall / torch.clamp(precision + recall, min=1e-8)
    iou = inter / torch.clamp(union, min=1.0)
    return {
        "precision": float(precision.mean().item()),
        "recall": float(recall.mean().item()),
        "f1": float(f1.mean().item()),
        "iou": float(iou.mean().item()),
        "intersection_voxels": float(inter.mean().item()),
        "union_voxels": float(union.mean().item()),
        "target_voxels": float(target_count.mean().item()),
        "pred_voxels": float(pred_count.mean().item()),
    }


def evaluate_avoidance_binary_metrics(pred_occupied: torch.Tensor, avoidance_volume: torch.Tensor) -> dict[str, float]:
    pred = _batch(pred_occupied).to(dtype=torch.bool)
    avoid = _batch(avoidance_volume).to(device=pred.device, dtype=torch.bool)
    violation = (pred & avoid).float().sum(dim=(1, 2, 3))
    avoid_count = avoid.float().sum(dim=(1, 2, 3))
    pred_count = pred.float().sum(dim=(1, 2, 3))
    violation_rate = violation / torch.clamp(avoid_count, min=1.0)
    violation_share = violation / torch.clamp(pred_count, min=1.0)
    return {
        "violation_rate": float(violation_rate.mean().item()),
        "violation_share": float(violation_share.mean().item()),
        "clean_rate": float((1.0 - violation_rate).mean().item()),
        "violation_voxels": float(violation.mean().item()),
        "avoidance_voxels": float(avoid_count.mean().item()),
    }


def _prepare_touchable_components(components: Sequence[torch.Tensor] | None, *, device: torch.device) -> list[torch.Tensor]:
    prepared: list[torch.Tensor] = []
    for component in components or []:
        tensor = _batch(component).to(device=device, dtype=torch.bool)
        prepared.append(tensor)
    return prepared


def evaluate_touchable_binary_metrics(
    pred_occupied: torch.Tensor,
    touchable_surface: torch.Tensor,
    touchable_forbidden_volume: torch.Tensor,
    *,
    touchable_surface_components: Sequence[torch.Tensor] | None = None,
) -> dict[str, float]:
    pred = _batch(pred_occupied).to(dtype=torch.bool)
    surface = _batch(touchable_surface).to(device=pred.device, dtype=torch.bool)
    forbidden = _batch(touchable_forbidden_volume).to(device=pred.device, dtype=torch.bool)
    surface_count = surface.float().sum(dim=(1, 2, 3))
    forbidden_count = forbidden.float().sum(dim=(1, 2, 3))
    touch_voxels = (pred & surface).float().sum(dim=(1, 2, 3))
    violation_voxels = (pred & forbidden).float().sum(dim=(1, 2, 3))

    components = _prepare_touchable_components(touchable_surface_components, device=pred.device)
    if components:
        hits = []
        for component in components:
            if component.shape[0] == 1 and pred.shape[0] != 1:
                component = component.expand(pred.shape[0], -1, -1, -1)
            hits.append((pred & component).any(dim=(1, 2, 3)).float())
        touched_component_count = torch.stack(hits, dim=0).sum(dim=0)
        component_count = pred.new_full((pred.shape[0],), float(len(components)), dtype=torch.float32)
        touch_rate = touched_component_count / torch.clamp(component_count, min=1.0)
    else:
        touched_component_count = pred.new_zeros((pred.shape[0],), dtype=torch.float32)
        component_count = pred.new_zeros((pred.shape[0],), dtype=torch.float32)
        touch_rate = touch_voxels / torch.clamp(surface_count, min=1.0)

    violation_rate = violation_voxels / torch.clamp(forbidden_count, min=1.0)
    contact_score = 0.5 * (touch_rate + (1.0 - violation_rate))
    return {
        "touch_rate": float(touch_rate.mean().item()),
        "violation_rate": float(violation_rate.mean().item()),
        "clean_rate": float((1.0 - violation_rate).mean().item()),
        "contact_score": float(contact_score.mean().item()),
        "touch_voxels": float(touch_voxels.mean().item()),
        "touchable_surface_voxels": float(surface_count.mean().item()),
        "touchable_forbidden_voxels": float(forbidden_count.mean().item()),
        "violation_voxels": float(violation_voxels.mean().item()),
        "touched_component_count": float(touched_component_count.mean().item()),
        "touchable_component_count": float(component_count.mean().item()),
    }


def _safe_empty_mesh_metrics(empty_distance: float = 1.0) -> dict[str, float]:
    return {
        "coverage": 0.0,
        "recall": 0.0,
        "precision": 0.0,
        "fscore": 0.0,
        "chamfer_l1": float(empty_distance),
        "chamfer_l2": float(empty_distance * empty_distance),
    }


def _mesh_to_tensors(mesh: o3d.geometry.TriangleMesh, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.triangles, dtype=np.int64)
    if vertices.size == 0:
        vertices = np.zeros((0, 3), dtype=np.float32)
    if faces.size == 0:
        faces = np.zeros((0, 3), dtype=np.int64)
    return torch.tensor(vertices, dtype=torch.float32, device=device), torch.tensor(faces, dtype=torch.int64, device=device)


def _sample_mesh_surface_points(vertices: torch.Tensor, faces: torch.Tensor, num_points: int, generator: torch.Generator) -> torch.Tensor:
    if vertices.shape[0] == 0 or faces.shape[0] == 0:
        return vertices.new_zeros((0, 3))
    tri = vertices[faces.long()]
    edge0 = tri[:, 1] - tri[:, 0]
    edge1 = tri[:, 2] - tri[:, 0]
    areas = torch.linalg.norm(torch.cross(edge0, edge1, dim=-1), dim=-1) * 0.5
    if float(areas.sum().item()) <= 0.0:
        index = torch.randint(0, vertices.shape[0], (num_points,), generator=generator, device=vertices.device)
        return vertices[index]
    face_index = torch.multinomial(areas / areas.sum(), num_samples=int(num_points), replacement=True, generator=generator)
    tri = tri[face_index]
    u = torch.rand(int(num_points), device=vertices.device, generator=generator)
    v = torch.rand(int(num_points), device=vertices.device, generator=generator)
    sqrt_u = torch.sqrt(u.clamp(min=1e-8))
    w0 = 1.0 - sqrt_u
    w1 = sqrt_u * (1.0 - v)
    w2 = sqrt_u * v
    return tri[:, 0] * w0[:, None] + tri[:, 1] * w1[:, None] + tri[:, 2] * w2[:, None]


def _min_pairwise_distances(source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if source.shape[0] == 0 or target.shape[0] == 0:
        return source.new_full((source.shape[0],), 1.0)
    distances = torch.cdist(source.float().unsqueeze(0), target.float().unsqueeze(0), p=2.0).squeeze(0)
    return distances.min(dim=1).values


def evaluate_mesh_pair_metrics(
    pred_mesh: o3d.geometry.TriangleMesh,
    target_mesh: o3d.geometry.TriangleMesh,
    *,
    num_points: int = 4096,
    threshold: float = 0.02,
    seed: int = 0,
    device: str | torch.device = "cpu",
) -> dict[str, float]:
    if mesh_empty(pred_mesh) or mesh_empty(target_mesh):
        return _safe_empty_mesh_metrics()
    torch_device = torch.device(device)
    pred_vertices, pred_faces = _mesh_to_tensors(pred_mesh, torch_device)
    target_vertices, target_faces = _mesh_to_tensors(target_mesh, torch_device)
    gen_pred = torch.Generator(device=torch_device)
    gen_target = torch.Generator(device=torch_device)
    gen_pred.manual_seed(int(seed))
    gen_target.manual_seed(int(seed) + 1)
    pred_points = _sample_mesh_surface_points(pred_vertices, pred_faces, int(num_points), gen_pred)
    target_points = _sample_mesh_surface_points(target_vertices, target_faces, int(num_points), gen_target)
    if pred_points.shape[0] == 0 or target_points.shape[0] == 0:
        return _safe_empty_mesh_metrics()
    target_to_pred = _min_pairwise_distances(target_points, pred_points)
    pred_to_target = _min_pairwise_distances(pred_points, target_points)
    recall = float((target_to_pred <= threshold).float().mean().item())
    precision = float((pred_to_target <= threshold).float().mean().item())
    fscore = 0.0 if recall + precision <= 1e-8 else float((2.0 * recall * precision) / (recall + precision))
    return {
        "coverage": recall,
        "recall": recall,
        "precision": precision,
        "fscore": fscore,
        "chamfer_l1": float(0.5 * (target_to_pred.mean() + pred_to_target.mean()).item()),
        "chamfer_l2": float(0.5 * (target_to_pred.square().mean() + pred_to_target.square().mean()).item()),
    }


def build_constraint_eval_targets(
    *,
    hull_meshes: Sequence[str | Path | o3d.geometry.TriangleMesh],
    avoidance_meshes: Sequence[str | Path | o3d.geometry.TriangleMesh] = (),
    touchable_meshes: Sequence[str | Path | o3d.geometry.TriangleMesh] = (),
    touchable_forbidden_meshes: Sequence[str | Path | o3d.geometry.TriangleMesh] = (),
    resolution: int = 64,
) -> ConstraintTargets:
    hull_parts = _load_meshes(hull_meshes)
    if not hull_parts:
        raise ValueError("At least one hull mesh is required for Arbor condition evaluation.")
    avoidance_parts = _load_meshes(avoidance_meshes)
    touchable_parts = _load_meshes(touchable_meshes)
    forbidden_parts = _load_meshes(touchable_forbidden_meshes)
    hull_mesh = merge_meshes(hull_parts)
    avoidance_mesh = merge_meshes(avoidance_parts)
    touchable_mesh = merge_meshes(touchable_parts)
    forbidden_mesh = merge_meshes(forbidden_parts)
    touch_components = tuple(voxelize_mesh_surface(mesh, resolution) for mesh in touchable_parts)
    return ConstraintTargets(
        hull_mesh=hull_mesh,
        avoidance_mesh=avoidance_mesh,
        touchable_mesh=touchable_mesh,
        touchable_forbidden_mesh=forbidden_mesh,
        hull_surface=voxelize_mesh_surface(hull_mesh, resolution),
        hull_volume=voxelize_mesh_occupancy(hull_mesh, resolution),
        avoidance_surface=voxelize_mesh_surface(avoidance_mesh, resolution),
        avoidance_volume=voxelize_mesh_occupancy(avoidance_mesh, resolution),
        touchable_surface=voxelize_mesh_surface(touchable_mesh, resolution),
        touchable_surface_components=touch_components,
        touchable_forbidden_volume=voxelize_mesh_occupancy(forbidden_mesh, resolution),
    )


def evaluate_constraint_following(
    *,
    prediction_mesh: str | Path | o3d.geometry.TriangleMesh,
    hull_meshes: Sequence[str | Path | o3d.geometry.TriangleMesh],
    avoidance_meshes: Sequence[str | Path | o3d.geometry.TriangleMesh] = (),
    touchable_meshes: Sequence[str | Path | o3d.geometry.TriangleMesh] = (),
    touchable_forbidden_meshes: Sequence[str | Path | o3d.geometry.TriangleMesh] = (),
    source_mesh: str | Path | o3d.geometry.TriangleMesh | None = None,
    resolution: int = 64,
    num_surface_points: int = 4096,
    distance_threshold: float = 0.02,
    seed: int = 0,
    mesh_metric_device: str | torch.device = "cpu",
) -> ConstraintEvaluation:
    pred_mesh = copy_mesh(prediction_mesh) if isinstance(prediction_mesh, o3d.geometry.TriangleMesh) else load_mesh(prediction_mesh)
    targets = build_constraint_eval_targets(
        hull_meshes=hull_meshes,
        avoidance_meshes=avoidance_meshes,
        touchable_meshes=touchable_meshes,
        touchable_forbidden_meshes=touchable_forbidden_meshes,
        resolution=resolution,
    )
    pred_surface = voxelize_mesh_surface(pred_mesh, resolution)
    pred_volume = voxelize_mesh_occupancy(pred_mesh, resolution)
    metrics: dict[str, Any] = {
        "resolution": int(resolution),
        "prediction_mesh": {
            "vertices": int(np.asarray(pred_mesh.vertices).shape[0]) if pred_mesh.has_vertices() else 0,
            "faces": int(np.asarray(pred_mesh.triangles).shape[0]) if pred_mesh.has_triangles() else 0,
        },
        "hull_surface": evaluate_binary_mask_metrics(pred_surface, targets.hull_surface),
        "hull_volume": evaluate_binary_mask_metrics(pred_volume, targets.hull_volume),
        "hull_mesh": evaluate_mesh_pair_metrics(
            pred_mesh,
            targets.hull_mesh,
            num_points=num_surface_points,
            threshold=distance_threshold,
            seed=seed,
            device=mesh_metric_device,
        ),
    }
    if avoidance_meshes:
        metrics["avoidance"] = evaluate_avoidance_binary_metrics(pred_volume, targets.avoidance_volume)
    else:
        metrics["avoidance"] = {"enabled": False}
    if touchable_meshes:
        metrics["touchable"] = evaluate_touchable_binary_metrics(
            pred_volume,
            targets.touchable_surface,
            targets.touchable_forbidden_volume,
            touchable_surface_components=targets.touchable_surface_components,
        )
    else:
        metrics["touchable"] = {"enabled": False}

    source_surface = None
    source_volume = None
    if source_mesh is not None:
        source = copy_mesh(source_mesh) if isinstance(source_mesh, o3d.geometry.TriangleMesh) else load_mesh(source_mesh)
        source_surface = voxelize_mesh_surface(source, resolution)
        source_volume = voxelize_mesh_occupancy(source, resolution)
        metrics["source_surface"] = evaluate_binary_mask_metrics(pred_surface, source_surface)
        metrics["source_volume"] = evaluate_binary_mask_metrics(pred_volume, source_volume)
        metrics["source_mesh"] = evaluate_mesh_pair_metrics(
            pred_mesh,
            source,
            num_points=num_surface_points,
            threshold=distance_threshold,
            seed=seed + 1,
            device=mesh_metric_device,
        )
    return ConstraintEvaluation(
        metrics=metrics,
        pred_surface=pred_surface,
        pred_volume=pred_volume,
        targets=targets,
        source_surface=source_surface,
        source_volume=source_volume,
    )


def load_sparse_surface(path: str | Path) -> torch.Tensor:
    path = Path(path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Sparse surface path does not exist: {path}")
    if path.suffix == ".npz":
        payload = np.load(path)
        if "surface" in payload:
            return torch.from_numpy(payload["surface"] > 0)
        if "arr_0" in payload:
            return torch.from_numpy(payload["arr_0"] > 0)
    if path.suffix == ".npy":
        return torch.from_numpy(np.load(path) > 0)
    if path.suffix in {".pt", ".pth"}:
        tensor = torch.load(path, map_location="cpu")
        if isinstance(tensor, torch.Tensor):
            return tensor > 0
    raise ValueError(f"Unsupported sparse surface artifact: {path}")


def add_sparse_surface_metrics(metrics: dict[str, Any], sparse_surface: torch.Tensor, targets: ConstraintTargets) -> None:
    sparse_surface = sparse_surface.bool()
    if sparse_surface.ndim == 4:
        sparse_surface = sparse_surface[0]
    metrics["sparse_structure_hull_surface"] = evaluate_binary_mask_metrics(sparse_surface, targets.hull_surface)
    if bool(torch.any(targets.avoidance_volume)):
        metrics["sparse_structure_avoidance"] = evaluate_avoidance_binary_metrics(sparse_surface, targets.avoidance_volume)
    if bool(torch.any(targets.touchable_surface)):
        metrics["sparse_structure_touchable"] = evaluate_touchable_binary_metrics(
            sparse_surface,
            targets.touchable_surface,
            targets.touchable_forbidden_volume,
            touchable_surface_components=targets.touchable_surface_components,
        )


def flatten_metrics(metrics: Mapping[str, Any]) -> dict[str, float | int | str | bool | None]:
    flat: dict[str, float | int | str | bool | None] = {}

    def visit(prefix: str, value: Any) -> None:
        if isinstance(value, Mapping):
            for key, child in value.items():
                child_prefix = f"{prefix}.{key}" if prefix else str(key)
                visit(child_prefix, child)
            return
        if isinstance(value, (float, int, str, bool)) or value is None:
            flat[prefix] = value

    visit("", metrics)
    return flat
