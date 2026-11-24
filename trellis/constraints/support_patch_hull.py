from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import open3d as o3d

from .base import ConstraintResult, GeometryConstraint
from .common import mesh_empty, sample_float, sample_int, submesh_from_triangle_indices, triangle_areas, triangle_arrays


class SupportPatchHullConstraint(GeometryConstraint):
    constraint_tag = "hull"
    family_group = "hull"
    display_name = "Extrema Crop Hull"

    def __init__(
        self,
        axis_weights: Sequence[float] = (0.30, 0.40, 0.30),
        num_sides: Sequence[int] = (1, 2),
        depth_ratio: Sequence[float] = (0.16, 0.32),
        min_triangles: int = 12,
        min_selected_area_ratio: float = 0.06,
        max_input_faces: Optional[int] = None,
    ):
        weights = np.asarray(axis_weights, dtype=np.float64)
        if weights.shape != (3,) or float(weights.sum()) <= 0.0:
            weights = np.asarray([0.30, 0.40, 0.30], dtype=np.float64)
        self.axis_weights = weights / float(weights.sum())
        self.num_sides = num_sides
        self.depth_ratio = depth_ratio
        self.min_triangles = max(8, int(min_triangles))
        self.min_selected_area_ratio = float(max(0.0, min_selected_area_ratio))
        self.max_input_faces = None if max_input_faces is None else int(max_input_faces)

    @classmethod
    def gallery_variants(cls):
        return (
            ("single-side", {"num_sides": (1, 1), "depth_ratio": (0.16, 0.28)}),
            ("balanced", {"num_sides": (1, 2), "depth_ratio": (0.18, 0.34)}),
            ("paired", {"num_sides": (2, 2), "depth_ratio": (0.24, 0.42)}),
        )

    def apply(
        self,
        mesh: o3d.geometry.TriangleMesh,
        rng: Optional[np.random.Generator] = None,
        context: Optional[dict] = None,
    ) -> ConstraintResult:
        if mesh_empty(mesh):
            return self._empty_result()
        rng = rng or np.random.default_rng()
        verts, tris = triangle_arrays(mesh)
        input_faces = int(tris.shape[0])
        areas = triangle_areas(verts, tris)
        total_area = float(areas.sum())
        if total_area <= 0.0:
            return self._empty_result({"empty_reason": "degenerate_mesh", "input_face_count": input_faces})

        tri_verts = verts[tris]
        tri_min = tri_verts.min(axis=1)
        tri_max = tri_verts.max(axis=1)
        centroids = tri_verts.mean(axis=1)
        bbox_min = verts.min(axis=0)
        bbox_max = verts.max(axis=0)
        extent = np.maximum(bbox_max - bbox_min, 1e-6)
        side_count = sample_int(self.num_sides, rng, "num_sides", minimum=1)
        depth = sample_float(self.depth_ratio, rng, "depth_ratio", minimum=1e-4)
        axis = int(rng.choice(np.asarray([0, 1, 2], dtype=np.int64), p=self.axis_weights))
        sides = [-1, 1] if side_count >= 2 else [(-1 if int(rng.integers(0, 2)) == 0 else 1)]
        selected_groups = []
        thresholds = []
        for side in sides:
            if side < 0:
                threshold = float(bbox_min[axis] + depth * float(extent[axis]))
                side_mask = tri_min[:, axis] <= threshold
            else:
                threshold = float(bbox_max[axis] - depth * float(extent[axis]))
                side_mask = tri_max[:, axis] >= threshold
            thresholds.append(threshold)
            side_idx = np.flatnonzero(side_mask).astype(np.int64)
            if side_idx.size > 0:
                selected_groups.append(side_idx)
        selected = np.unique(np.concatenate(selected_groups, axis=0)).astype(np.int64) if selected_groups else np.zeros((0,), dtype=np.int64)
        selected_area = float(areas[selected].sum()) if selected.size > 0 else 0.0
        if selected.size < self.min_triangles or selected_area / max(total_area, 1e-8) < self.min_selected_area_ratio:
            order = np.argsort(centroids[:, axis], kind="mergesort")
            count = max(self.min_triangles, int(0.12 * tris.shape[0]))
            if any(side < 0 for side in sides) and any(side > 0 for side in sides):
                lo = order[: count // 2]
                hi = order[-(count - lo.shape[0]) :]
                selected = np.unique(np.concatenate([lo, hi], axis=0)).astype(np.int64)
            elif any(side < 0 for side in sides):
                selected = order[:count].astype(np.int64)
            else:
                selected = order[-count:].astype(np.int64)
            selected_area = float(areas[selected].sum()) if selected.size > 0 else 0.0
        if selected.size == 0:
            return self._empty_result({"empty_reason": "no_extrema_crop", "input_face_count": input_faces})

        out = submesh_from_triangle_indices(verts, tris, selected)
        aux = {
            "selected_axis": int(axis),
            "selected_sides": [int(side) for side in sides],
            "selected_depth": float(depth),
            "selected_thresholds": [float(value) for value in thresholds],
            "selected_triangles": int(selected.shape[0]),
            "selected_surface_area": float(selected_area),
            "selected_area_ratio": float(selected_area / max(total_area, 1e-8)),
            "selected_area_ratio_threshold": float(self.min_selected_area_ratio),
            "input_face_count": input_faces,
            "working_face_count": int(tris.shape[0]),
            "mesh_simplified_for_constraint": False,
        }
        return self._single_component_result(out, aux)
