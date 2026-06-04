from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import open3d as o3d

from .base import ConstraintResult, GeometryConstraint
from .common import mesh_empty, sample_float, submesh_from_triangle_indices, triangle_areas, triangle_arrays, triangle_centroids


class SymmetryAnchorHullConstraint(GeometryConstraint):
    constraint_tag = "hull"
    family_group = "hull"
    display_name = "Symmetry Anchor Hull"

    def __init__(
        self,
        symmetry_axes: Sequence[int] = (0, 2),
        band_center_ratio: Sequence[float] = (0.18, 0.42),
        band_width_ratio: Sequence[float] = (0.10, 0.22),
        focus_width_ratio: Sequence[float] = (0.45, 0.85),
        rotation_angle_deg: Sequence[float] = (0.0, 35.0),
        min_triangles: int = 20,
        min_selected_area_ratio: float = 0.06,
    ):
        self.symmetry_axes = tuple(int(axis) for axis in symmetry_axes)
        self.band_center_ratio = band_center_ratio
        self.band_width_ratio = band_width_ratio
        self.focus_width_ratio = focus_width_ratio
        self.rotation_angle_deg = rotation_angle_deg
        self.min_triangles = max(8, int(min_triangles))
        self.min_selected_area_ratio = float(max(0.0, min_selected_area_ratio))

    @classmethod
    def gallery_variants(cls):
        return (
            ("narrow", {"band_width_ratio": (0.08, 0.12), "focus_width_ratio": (0.35, 0.55), "min_selected_area_ratio": 0.05}),
            ("balanced", {"band_width_ratio": (0.10, 0.18), "focus_width_ratio": (0.45, 0.70), "min_selected_area_ratio": 0.06}),
            ("wide", {"band_width_ratio": (0.14, 0.26), "focus_width_ratio": (0.60, 0.95), "min_selected_area_ratio": 0.08}),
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
        centroids = triangle_centroids(verts, tris)
        areas = triangle_areas(verts, tris)
        total_area = float(areas.sum())
        center = 0.5 * (centroids.min(axis=0) + centroids.max(axis=0))
        extent = np.maximum(centroids.max(axis=0) - centroids.min(axis=0), 1e-6)

        axis = int(rng.choice(np.asarray(self.symmetry_axes, dtype=np.int64)))
        side_distance = sample_float(self.band_center_ratio, rng, "band_center_ratio") * 0.5 * float(extent[axis])
        base_band_width = sample_float(self.band_width_ratio, rng, "band_width_ratio", minimum=1e-4) * float(extent[axis])
        base_focus_width = sample_float(self.focus_width_ratio, rng, "focus_width_ratio", minimum=1e-4) * float(max(extent[0], extent[2]))

        centered = centroids - center.reshape(1, 3)
        xz = centered[:, [0, 2]]
        if axis in (0, 2):
            angle_deg = sample_float(self.rotation_angle_deg, rng, "rotation_angle_deg", minimum=0.0)
            if rng.random() < 0.5:
                angle_deg = -angle_deg
            theta = np.deg2rad(angle_deg)
            direction = np.asarray([np.cos(theta), np.sin(theta)], dtype=np.float64)
            ortho = np.asarray([-direction[1], direction[0]], dtype=np.float64)
            axis_abs = np.abs(xz @ direction)
            focus_abs = np.abs(xz @ ortho)
        else:
            angle_deg = 0.0
            direction = np.asarray([1.0, 0.0], dtype=np.float64)
            ortho = np.asarray([0.0, 1.0], dtype=np.float64)
            axis_abs = np.abs(centered[:, axis])
            focus_abs = np.abs(xz @ ortho)
        best_idx = np.zeros((0,), dtype=np.int64)
        best_area = 0.0
        best_band = base_band_width
        best_focus = base_focus_width
        for multiplier in (1.0, 1.5, 2.0, 2.75):
            band_width = base_band_width * multiplier
            focus_width = base_focus_width * multiplier
            mask = (np.abs(axis_abs - side_distance) <= 0.5 * band_width) & (focus_abs <= 0.5 * focus_width)
            idx = np.flatnonzero(mask)
            if idx.shape[0] < self.min_triangles:
                continue
            selected_area = float(areas[idx].sum())
            if selected_area > best_area:
                best_idx = idx
                best_area = selected_area
                best_band = band_width
                best_focus = focus_width
            if total_area > 0.0 and selected_area / total_area >= self.min_selected_area_ratio:
                break

        if best_idx.shape[0] < self.min_triangles or (total_area > 0.0 and best_area / total_area < self.min_selected_area_ratio):
            return self._empty_result({"empty_reason": "no_symmetric_band"})

        out = submesh_from_triangle_indices(verts, tris, best_idx)
        aux = {
            "symmetry_axis": axis,
            "rotation_angle_deg": float(angle_deg),
            "direction_xz": direction.tolist(),
            "orthogonal_xz": ortho.tolist(),
            "band_center_distance": float(side_distance),
            "band_width": float(best_band),
            "focus_width": float(best_focus),
            "selected_surface_area": float(best_area),
            "selected_area_ratio": float(best_area / total_area) if total_area > 0.0 else 0.0,
            "selected_area_ratio_threshold": float(self.min_selected_area_ratio),
        }
        return self._single_component_result(out, aux)
