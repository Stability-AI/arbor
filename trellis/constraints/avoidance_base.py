from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np
import open3d as o3d

from .base import ConstraintResult, GeometryConstraint
from .common import (
    aabb_valid_in_empty_space,
    aabbs_to_mesh,
    canonical_bounds_from_grid,
    canonical_center_and_extent,
    choose_nonempty_components,
    connected_components_3d,
    component_touch_faces,
    dilate_binary_mask,
    fit_component_boxes,
    grid_bounds_from_canonical,
    hard_edge_triangle_mesh,
    mesh_bounds,
    mesh_empty,
    sample_float,
    triangle_arrays,
    triangle_centroids,
    triangle_normals,
    voxel_mask_to_mesh,
    voxelize_mesh_occupancy,
    voxelize_mesh_surface,
)


class BaseAvoidanceConstraint(GeometryConstraint):
    constraint_tag = "avoidance"
    family_group = "avoidance"
    display_name = "Avoidance Constraint"

    def __init__(
        self,
        sampling_resolution: int = 48,
        mesh_clearance: float = 0.02,
        max_pairwise_iou: float = 1.0,
        max_boxes: int = 3,
        max_outward_shift_steps: int = 12,
    ):
        self.sampling_resolution = max(16, int(sampling_resolution))
        self.mesh_clearance = float(max(0.0, mesh_clearance))
        self.max_pairwise_iou = float(np.clip(max_pairwise_iou, 0.0, 1.0))
        self.max_boxes = max(1, int(max_boxes))
        self.max_outward_shift_steps = max(0, int(max_outward_shift_steps))

    def _occupied_grid(self, mesh: o3d.geometry.TriangleMesh) -> np.ndarray:
        occ = voxelize_mesh_occupancy(mesh, self.sampling_resolution)
        occ |= voxelize_mesh_surface(mesh, self.sampling_resolution)
        return occ

    def _clearance_voxels(self) -> int:
        return int(np.ceil(self.mesh_clearance * float(self.sampling_resolution)))

    @staticmethod
    def _serialize_aabbs(aabbs: Sequence[Tuple[np.ndarray, np.ndarray]]) -> list:
        return [[min_bound.tolist(), max_bound.tolist()] for min_bound, max_bound in aabbs]

    def _result_from_aabbs(self, aabbs: Sequence[Tuple[np.ndarray, np.ndarray]], aux: Optional[dict] = None) -> ConstraintResult:
        valid = [(np.asarray(min_b, dtype=np.float32), np.asarray(max_b, dtype=np.float32)) for min_b, max_b in aabbs]
        if len(valid) == 0:
            return self._empty_result(aux)
        mesh = hard_edge_triangle_mesh(aabbs_to_mesh(valid))
        payload = dict(aux or {})
        payload["aabbs"] = self._serialize_aabbs(valid)
        payload["box_count"] = int(len(valid))
        return self._single_component_result(mesh, payload)

    def _result_from_voxel_mask(
        self,
        mask: np.ndarray,
        *,
        aux: Optional[dict] = None,
        grid_origin: Optional[np.ndarray] = None,
    ) -> ConstraintResult:
        mask = np.asarray(mask, dtype=bool)
        if mask.ndim != 3 or not mask.any():
            return self._empty_result(aux)
        mesh = hard_edge_triangle_mesh(
            voxel_mask_to_mesh(mask, resolution=self.sampling_resolution, origin=grid_origin)
        )
        if mesh_empty(mesh):
            return self._empty_result(aux)
        payload = dict(aux or {})
        payload["voxel_count"] = int(mask.sum())
        if grid_origin is not None:
            payload["grid_origin"] = np.asarray(grid_origin, dtype=np.int64).tolist()
        return self._single_component_result(mesh, payload)

    def _project_candidate_along_axis(
        self,
        occupied: np.ndarray,
        candidate: Tuple[np.ndarray, np.ndarray],
        *,
        axis: int,
        direction: float,
        existing_aabbs: Optional[Sequence[Tuple[np.ndarray, np.ndarray]]] = None,
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        axis = int(np.clip(axis, 0, 2))
        direction = 1.0 if float(direction) >= 0.0 else -1.0
        step_size = 1.0 / float(self.sampling_resolution)
        min_bound = np.asarray(candidate[0], dtype=np.float32).copy()
        max_bound = np.asarray(candidate[1], dtype=np.float32).copy()
        for _ in range(self.max_outward_shift_steps + 1):
            if aabb_valid_in_empty_space(
                min_bound,
                max_bound,
                occupied,
                clearance_voxels=self._clearance_voxels(),
                existing_aabbs=existing_aabbs,
                max_pairwise_iou=self.max_pairwise_iou,
            ):
                return (min_bound.copy(), max_bound.copy())
            min_bound[axis] += direction * step_size
            max_bound[axis] += direction * step_size
            if max_bound[axis] <= -0.5 or min_bound[axis] >= 0.5:
                break
        return None

    def _filter_candidate_aabbs(
        self,
        occupied: np.ndarray,
        candidates: Sequence[Tuple[np.ndarray, np.ndarray]],
    ) -> list[Tuple[np.ndarray, np.ndarray]]:
        valid: list[Tuple[np.ndarray, np.ndarray]] = []
        clearance_schedule = [self._clearance_voxels(), max(0, self._clearance_voxels() // 2), 0]
        for clearance_voxels in clearance_schedule:
            for min_bound, max_bound in candidates:
                candidate = (np.asarray(min_bound, dtype=np.float32), np.asarray(max_bound, dtype=np.float32))
                if any(np.allclose(candidate[0], existing[0]) and np.allclose(candidate[1], existing[1]) for existing in valid):
                    continue
                if aabb_valid_in_empty_space(
                    min_bound,
                    max_bound,
                    occupied,
                    clearance_voxels=clearance_voxels,
                    existing_aabbs=valid,
                    max_pairwise_iou=self.max_pairwise_iou,
                ):
                    valid.append(candidate)
                if len(valid) >= self.max_boxes:
                    break
            if len(valid) > 0:
                break
        return valid

    def _near_field_empty_mask(
        self,
        occupied: np.ndarray,
        *,
        min_steps: int = 1,
        max_steps: int = 4,
    ) -> np.ndarray:
        if max_steps <= 0:
            return np.zeros_like(occupied, dtype=bool)
        outer = dilate_binary_mask(occupied, steps=max_steps, connectivity=26)
        inner = dilate_binary_mask(occupied, steps=max(0, min_steps), connectivity=26) if min_steps > 0 else occupied.copy()
        shell = outer & (~inner) & (~occupied)
        return shell


def local_free_space_components(
    mesh: o3d.geometry.TriangleMesh,
    occupied: np.ndarray,
    *,
    margin_ratio: float,
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    center, extent = canonical_center_and_extent(mesh)
    margin = np.maximum(np.asarray(extent) * float(margin_ratio), 0.04)
    min_bound = np.maximum(center - 0.5 * extent - margin, -0.5)
    max_bound = np.minimum(center + 0.5 * extent + margin, 0.5)
    grid_min, grid_max = grid_bounds_from_canonical(min_bound, max_bound, occupied.shape[0])
    local_occ = occupied[
        grid_min[0] : grid_max[0] + 1,
        grid_min[1] : grid_max[1] + 1,
        grid_min[2] : grid_max[2] + 1,
    ]
    local_free = ~local_occ
    return connected_components_3d(local_free), grid_min, grid_max


def component_boxes_to_canonical(
    components: Sequence[np.ndarray],
    *,
    grid_origin: np.ndarray,
    resolution: int,
    max_boxes: int,
) -> list[Tuple[np.ndarray, np.ndarray]]:
    boxes: list[Tuple[np.ndarray, np.ndarray]] = []
    for component in components:
        local_boxes = fit_component_boxes(component, max_boxes=max_boxes)
        for grid_min, grid_max in local_boxes:
            global_min = np.asarray(grid_min, dtype=np.int64) + np.asarray(grid_origin, dtype=np.int64)
            global_max = np.asarray(grid_max, dtype=np.int64) + np.asarray(grid_origin, dtype=np.int64)
            boxes.append(canonical_bounds_from_grid(global_min, global_max, resolution))
    return boxes


def choose_component_by_volume(components: Sequence[np.ndarray], rng: np.random.Generator) -> Optional[np.ndarray]:
    if len(components) == 0:
        return None
    volumes = np.asarray([component.shape[0] for component in components], dtype=np.float64)
    probs = volumes / np.maximum(volumes.sum(), 1e-8)
    return components[int(rng.choice(len(components), p=probs))]


def build_surface_clearance_aabb(
    source_mesh: o3d.geometry.TriangleMesh,
    patch_mesh: o3d.geometry.TriangleMesh,
    *,
    depth_ratio: float,
    lateral_expand_ratio: float,
) -> Optional[Tuple[np.ndarray, np.ndarray, dict]]:
    if mesh_empty(source_mesh) or mesh_empty(patch_mesh):
        return None
    source_center, source_extent = canonical_center_and_extent(source_mesh)
    patch_min, patch_max = mesh_bounds(patch_mesh)
    verts, tris = triangle_arrays(patch_mesh)
    normals = triangle_normals(verts, tris)
    centers = triangle_centroids(verts, tris)
    if normals.shape[0] == 0:
        return None
    mean_normal = normals.mean(axis=0)
    norm = float(np.linalg.norm(mean_normal))
    if norm <= 1e-6:
        return None
    mean_normal = mean_normal / norm
    axis = int(np.argmax(np.abs(mean_normal)))
    sign = 1.0 if float(mean_normal[axis]) >= 0.0 else -1.0
    patch_center = centers.mean(axis=0)
    depth = max(0.02, float(depth_ratio) * float(source_extent[axis]))
    expand = np.maximum(source_extent * float(lateral_expand_ratio), 0.01)
    surface_gap = max(0.015, 0.03 * float(source_extent[axis]))
    min_bound = patch_min.copy() - expand
    max_bound = patch_max.copy() + expand
    if sign < 0:
        max_bound[axis] = patch_min[axis] - surface_gap
        min_bound[axis] = max_bound[axis] - depth
    else:
        min_bound[axis] = patch_max[axis] + surface_gap
        max_bound[axis] = min_bound[axis] + depth
    min_bound = np.maximum(min_bound, -0.5)
    max_bound = np.minimum(max_bound, 0.5)
    if np.any(max_bound <= min_bound):
        return None
    return (min_bound.astype(np.float32), max_bound.astype(np.float32), {"axis": axis, "sign": sign, "patch_center": patch_center.tolist()})
