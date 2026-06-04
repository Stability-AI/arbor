from __future__ import annotations

from typing import Mapping, Optional

import numpy as np
import open3d as o3d

from .base import ConstraintResult, GeometryConstraint
from .common import mesh_empty, normalize_weights, submesh_from_triangle_indices, triangle_areas, triangle_arrays, triangle_centroids

ROI_MODES = ("core_mass", "outer_shell")


class PlanarPatchHullConstraint(GeometryConstraint):
    constraint_tag = "hull"
    family_group = "hull"
    display_name = "ROI Selection Hull"

    def __init__(
        self,
        mode_weights: Optional[Mapping[str, float]] = None,
        core_percentile=(0.80, 0.90),
        shell_percentile=(0.80, 0.92),
        min_triangles: int = 16,
        min_selected_area_ratio: float = 0.06,
        max_input_faces: Optional[int] = 3200,
    ):
        self.mode_weights = normalize_weights(
            mode_weights,
            allowed=ROI_MODES,
            default={"core_mass": 0.65, "outer_shell": 0.35},
            name="mode_weights",
        )
        self.core_percentile = tuple(float(x) for x in core_percentile)
        self.shell_percentile = tuple(float(x) for x in shell_percentile)
        self.min_triangles = max(8, int(min_triangles))
        self.min_selected_area_ratio = float(max(0.0, min_selected_area_ratio))
        self.max_input_faces = None if max_input_faces is None else int(max_input_faces)

    @classmethod
    def gallery_variants(cls):
        return (
            ("core", {"mode_weights": {"core_mass": 1.0, "outer_shell": 0.0}}),
            ("mixed", {"mode_weights": {"core_mass": 0.65, "outer_shell": 0.35}}),
            ("outer", {"mode_weights": {"core_mass": 0.0, "outer_shell": 1.0}}),
        )

    def _pick_mode(self, rng: np.random.Generator) -> str:
        keys = list(self.mode_weights.keys())
        weights = np.asarray([self.mode_weights[key] for key in keys], dtype=np.float64)
        weights = weights / np.maximum(weights.sum(), 1e-8)
        return str(keys[int(rng.choice(len(keys), p=weights))])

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
        centroids = triangle_centroids(verts, tris)
        areas = triangle_areas(verts, tris)
        total_area = float(areas.sum())
        if total_area <= 0.0:
            return self._empty_result({"empty_reason": "degenerate_mesh", "input_face_count": input_faces})

        center = centroids.mean(axis=0)
        radial_triangles = np.linalg.norm(centroids - center[None, :], axis=1)
        mode = self._pick_mode(rng)
        percentile_spec = self.shell_percentile if mode == "outer_shell" else self.core_percentile
        percentile = float(rng.uniform(percentile_spec[0], percentile_spec[1]))
        order = np.argsort(radial_triangles, kind="mergesort")
        keep_count = int(np.ceil(percentile * float(tris.shape[0])))
        keep_count = int(np.clip(keep_count, self.min_triangles, int(tris.shape[0])))
        core_mask = np.zeros((tris.shape[0],), dtype=bool)
        core_mask[order[:keep_count]] = True
        threshold = float(radial_triangles[order[min(keep_count - 1, order.shape[0] - 1)]])
        selected_mask = ~core_mask if mode == "outer_shell" else core_mask
        selected = np.flatnonzero(selected_mask).astype(np.int64)
        selected_area = float(areas[selected].sum()) if selected.size > 0 else 0.0
        if selected.size < self.min_triangles or selected_area / max(total_area, 1e-8) < self.min_selected_area_ratio:
            count = max(self.min_triangles, int(0.12 * tris.shape[0]))
            if mode == "outer_shell":
                selected_mask = np.zeros((tris.shape[0],), dtype=bool)
                selected_mask[order[-count:]] = True
            else:
                selected_mask = np.zeros((tris.shape[0],), dtype=bool)
                selected_mask[order[:count]] = True
            selected = np.flatnonzero(selected_mask).astype(np.int64)
        selected_area = float(areas[selected].sum()) if selected.size > 0 else 0.0
        if selected.size == 0:
            return self._empty_result({"empty_reason": f"{mode}_selection_empty", "input_face_count": input_faces})

        out = submesh_from_triangle_indices(verts, tris, selected)
        aux = {
            "roi_mode": mode,
            "roi_center": center.astype(np.float32).tolist(),
            "radius_percentile": float(percentile),
            "radius_threshold": float(threshold),
            "selected_triangles": int(selected.shape[0]),
            "selected_surface_area": float(selected_area),
            "selected_area_ratio": float(selected_area / max(total_area, 1e-8)),
            "selected_area_ratio_threshold": float(self.min_selected_area_ratio),
            "input_face_count": input_faces,
            "working_face_count": int(tris.shape[0]),
            "mesh_simplified_for_constraint": False,
        }
        return self._single_component_result(out, aux)
