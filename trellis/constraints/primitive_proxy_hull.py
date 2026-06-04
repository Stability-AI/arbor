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

PROXY_MODES = ("sphere", "plane_band", "cylinder_band")


def _random_unit_vector(rng: np.random.Generator) -> np.ndarray:
    vec = rng.normal(size=3)
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-8:
        return np.asarray([0.0, 1.0, 0.0], dtype=np.float64)
    return vec / norm


class PrimitiveProxyHullConstraint(GeometryConstraint):
    constraint_tag = "hull"
    family_group = "hull"
    display_name = "Primitive Proxy Hull"

    def __init__(
        self,
        mode_weights: Optional[Mapping[str, float]] = None,
        sphere_radius_ratio: Sequence[float] = (0.16, 0.34),
        plane_band_ratio: Sequence[float] = (0.12, 0.24),
        cylinder_radius_ratio: Sequence[float] = (0.12, 0.28),
        center_jitter_ratio: Sequence[float] = (0.00, 0.12),
        min_triangles: int = 18,
        min_selected_area_ratio: float = 0.06,
    ):
        self.mode_weights = normalize_weights(
            mode_weights,
            allowed=PROXY_MODES,
            default={"sphere": 0.30, "plane_band": 0.45, "cylinder_band": 0.25},
            name="mode_weights",
        )
        self.sphere_radius_ratio = sphere_radius_ratio
        self.plane_band_ratio = plane_band_ratio
        self.cylinder_radius_ratio = cylinder_radius_ratio
        self.center_jitter_ratio = center_jitter_ratio
        self.min_triangles = max(8, int(min_triangles))
        self.min_selected_area_ratio = float(max(0.0, min_selected_area_ratio))

    @classmethod
    def gallery_variants(cls):
        return (
            ("sphere", {"mode_weights": {"sphere": 1.0, "plane_band": 0.0, "cylinder_band": 0.0}}),
            ("plane-band", {"mode_weights": {"sphere": 0.0, "plane_band": 1.0, "cylinder_band": 0.0}}),
            ("cylinder", {"mode_weights": {"sphere": 0.0, "plane_band": 0.0, "cylinder_band": 1.0}}),
        )

    def _jittered_center(self, center: np.ndarray, extent: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        jitter = sample_float(self.center_jitter_ratio, rng, "center_jitter_ratio", minimum=0.0)
        return center + rng.uniform(-jitter, jitter, size=3) * extent

    def _sphere_mask(self, centroids, center, extent, rng):
        sphere_center = self._jittered_center(center, extent, rng)
        radius = sample_float(self.sphere_radius_ratio, rng, "sphere_radius_ratio", minimum=1e-4) * float(extent.mean())
        dist = np.linalg.norm(centroids - sphere_center[None, :], axis=1)
        return dist <= radius, {"mode": "sphere", "center": sphere_center.tolist(), "radius": float(radius)}

    def _plane_band_mask(self, centroids, center, extent, rng):
        normal = _random_unit_vector(rng)
        pivot = self._jittered_center(center, extent, rng)
        band = sample_float(self.plane_band_ratio, rng, "plane_band_ratio", minimum=1e-4) * float(extent.mean())
        signed = (centroids - pivot[None, :]) @ normal
        return np.abs(signed) <= 0.5 * band, {"mode": "plane_band", "normal": normal.tolist(), "band": float(band)}

    def _cylinder_mask(self, centroids, center, extent, rng):
        axis = _random_unit_vector(rng)
        cyl_center = self._jittered_center(center, extent, rng)
        rel = centroids - cyl_center[None, :]
        axial = np.outer(rel @ axis, axis)
        radial = rel - axial
        radius = sample_float(self.cylinder_radius_ratio, rng, "cylinder_radius_ratio", minimum=1e-4) * float(extent.mean())
        radial_dist = np.linalg.norm(radial, axis=1)
        return radial_dist <= radius, {"mode": "cylinder_band", "axis": axis.tolist(), "radius": float(radius)}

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

        mode = sample_weighted_key(self.mode_weights, rng)
        if mode == "sphere":
            candidates = [self._sphere_mask(centroids, center, extent, rng), self._plane_band_mask(centroids, center, extent, rng)]
        elif mode == "cylinder_band":
            candidates = [self._cylinder_mask(centroids, center, extent, rng), self._plane_band_mask(centroids, center, extent, rng)]
        else:
            candidates = [self._plane_band_mask(centroids, center, extent, rng), self._sphere_mask(centroids, center, extent, rng)]

        best_idx = np.zeros((0,), dtype=np.int64)
        best_area = 0.0
        best_aux = {}
        for mask, aux in candidates:
            idx = np.flatnonzero(mask)
            if idx.shape[0] < self.min_triangles:
                continue
            selected_area = float(areas[idx].sum())
            if selected_area > best_area:
                best_idx = idx
                best_area = selected_area
                best_aux = aux
            if total_area > 0.0 and selected_area / total_area >= self.min_selected_area_ratio:
                break

        if best_idx.shape[0] < self.min_triangles or (total_area > 0.0 and best_area / total_area < self.min_selected_area_ratio):
            return self._empty_result({"empty_reason": f"{mode}_selection_too_small"})

        out = submesh_from_triangle_indices(verts, tris, best_idx)
        best_aux.update(
            {
                "selected_triangles": int(best_idx.shape[0]),
                "selected_surface_area": float(best_area),
                "selected_area_ratio": float(best_area / total_area) if total_area > 0.0 else 0.0,
                "selected_area_ratio_threshold": float(self.min_selected_area_ratio),
            }
        )
        return self._single_component_result(out, best_aux)
