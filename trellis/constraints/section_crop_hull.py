from __future__ import annotations

from typing import Mapping, Optional, Sequence

import numpy as np
import open3d as o3d

from .base import ConstraintResult, GeometryConstraint
from .common import (
    mesh_empty,
    normalize_weights,
    sample_float,
    sample_weighted_key,
    submesh_from_triangle_indices,
    triangle_areas,
    triangle_arrays,
    triangle_centroids,
)

SECTION_MODES = ("half", "quarter", "slab")


class SectionCropHullConstraint(GeometryConstraint):
    constraint_tag = "hull"
    family_group = "hull"
    display_name = "Section Crop Hull"

    def __init__(
        self,
        mode_weights: Optional[Mapping[str, float]] = None,
        slab_width_ratio: Sequence[float] = (0.18, 0.45),
        center_offset_ratio: Sequence[float] = (-0.08, 0.08),
        min_triangles: int = 32,
        max_attempts: int = 12,
        min_selected_area_ratio: float = 0.22,
    ):
        self.mode_weights = normalize_weights(
            mode_weights,
            allowed=SECTION_MODES,
            default={"half": 0.68, "quarter": 0.32, "slab": 0.0},
            name="mode_weights",
        )
        self.slab_width_ratio = tuple(float(x) for x in slab_width_ratio)
        self.center_offset_ratio = tuple(float(x) for x in center_offset_ratio)
        self.min_triangles = max(8, int(min_triangles))
        self.max_attempts = max(1, int(max_attempts))
        self.min_selected_area_ratio = float(max(0.0, min_selected_area_ratio))

    @classmethod
    def gallery_variants(cls):
        return (
            ("half", {"mode_weights": {"half": 1.0, "quarter": 0.0, "slab": 0.0}}),
            ("quarter", {"mode_weights": {"half": 0.0, "quarter": 1.0, "slab": 0.0}}),
            (
                "slab",
                {
                    "mode_weights": {"half": 0.0, "quarter": 0.0, "slab": 1.0},
                    "slab_width_ratio": (0.12, 0.24),
                },
            ),
        )

    def _sample_mask(self, centroids: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, dict]:
        coord_min = centroids.min(axis=0)
        coord_max = centroids.max(axis=0)
        extent = np.maximum(coord_max - coord_min, 1e-6)
        center = 0.5 * (coord_min + coord_max)
        mode = sample_weighted_key(self.mode_weights, rng)

        if mode == "half":
            axis = int(rng.integers(0, 3))
            side = -1 if int(rng.integers(0, 2)) == 0 else 1
            offset = sample_float(self.center_offset_ratio, rng, "center_offset_ratio") * float(extent[axis])
            pivot = float(center[axis] + offset)
            mask = centroids[:, axis] <= pivot if side < 0 else centroids[:, axis] >= pivot
            return mask, {"mode": mode, "axis": axis, "side": side, "pivot": pivot}

        if mode == "quarter":
            axes = rng.choice(np.arange(3), size=2, replace=False)
            mask = np.ones((centroids.shape[0],), dtype=bool)
            sides = []
            pivots = []
            for axis in axes.tolist():
                side = -1 if int(rng.integers(0, 2)) == 0 else 1
                offset = sample_float(self.center_offset_ratio, rng, "center_offset_ratio") * float(extent[axis])
                pivot = float(center[axis] + offset)
                mask &= centroids[:, axis] <= pivot if side < 0 else centroids[:, axis] >= pivot
                sides.append(side)
                pivots.append(pivot)
            return mask, {"mode": mode, "axes": axes.tolist(), "sides": sides, "pivots": pivots}

        axis = int(rng.integers(0, 3))
        width = sample_float(self.slab_width_ratio, rng, "slab_width_ratio", minimum=1e-3) * float(extent[axis])
        offset = sample_float(self.center_offset_ratio, rng, "center_offset_ratio") * float(extent[axis])
        slab_center = float(center[axis] + offset)
        half_width = 0.5 * float(width)
        mask = np.abs(centroids[:, axis] - slab_center) <= half_width
        return mask, {
            "mode": mode,
            "axis": axis,
            "slab_center": slab_center,
            "slab_width": float(width),
        }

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
        best_idx = np.zeros((0,), dtype=np.int64)
        best_aux = {}
        best_score = -np.inf
        for _ in range(self.max_attempts):
            mask, aux = self._sample_mask(centroids, rng)
            idx = np.flatnonzero(mask)
            if idx.shape[0] < self.min_triangles:
                continue
            selected_area = float(areas[idx].sum())
            if selected_area <= 0.0:
                continue
            area_ratio = selected_area / max(total_area, 1e-8)
            if area_ratio < self.min_selected_area_ratio:
                continue
            coverage_bonus = min(area_ratio / 0.55, 1.0)
            if aux["mode"] == "half":
                score = 1.0 + 0.7 * coverage_bonus
            elif aux["mode"] == "quarter":
                score = 0.8 + 0.5 * coverage_bonus
            else:
                score = 0.2 + 0.2 * coverage_bonus
            if score > best_score:
                best_score = float(score)
                best_idx = idx
                best_aux = aux

        if best_idx.shape[0] == 0:
            return self._empty_result({"empty_reason": "no_valid_crop"})

        out = submesh_from_triangle_indices(verts, tris, best_idx)
        aux = dict(best_aux)
        aux.update(
            {
                "selected_triangles": int(best_idx.shape[0]),
                "selected_surface_area": float(areas[best_idx].sum()),
                "selected_area_ratio": float(areas[best_idx].sum() / max(total_area, 1e-8)),
            }
        )
        return self._single_component_result(out, aux)
