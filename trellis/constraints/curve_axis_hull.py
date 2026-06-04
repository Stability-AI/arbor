from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import open3d as o3d

from .base import ConstraintResult, GeometryConstraint
from .common import (
    mesh_empty,
    prepare_mesh_for_constraint,
    sample_float,
    submesh_from_triangle_indices,
    triangle_areas,
    triangle_arrays,
    triangle_centroids,
)


class CurveAxisHullConstraint(GeometryConstraint):
    constraint_tag = "hull"
    family_group = "hull"
    display_name = "Curve Axis Hull"

    def __init__(
        self,
        radius_ratio: Sequence[float] = (0.14, 0.30),
        segment_ratio: Sequence[float] = (0.55, 0.90),
        center_offset_ratio: Sequence[float] = (-0.08, 0.08),
        min_triangles: int = 16,
        max_input_faces: Optional[int] = 3200,
    ):
        self.radius_ratio = radius_ratio
        self.segment_ratio = segment_ratio
        self.center_offset_ratio = center_offset_ratio
        self.min_triangles = max(8, int(min_triangles))
        self.max_input_faces = None if max_input_faces is None else int(max_input_faces)

    @classmethod
    def gallery_variants(cls):
        return (
            ("thin", {"radius_ratio": (0.10, 0.16), "segment_ratio": (0.45, 0.65)}),
            ("balanced", {"radius_ratio": (0.14, 0.24), "segment_ratio": (0.60, 0.82)}),
            ("thick", {"radius_ratio": (0.22, 0.34), "segment_ratio": (0.75, 0.96)}),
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
        working, simplified, input_faces = prepare_mesh_for_constraint(mesh, self.max_input_faces)
        verts, tris = triangle_arrays(working)
        centroids = triangle_centroids(verts, tris)
        areas = triangle_areas(verts, tris)
        center = 0.5 * (centroids.min(axis=0) + centroids.max(axis=0))
        extent = np.maximum(centroids.max(axis=0) - centroids.min(axis=0), 1e-6)
        axis = int(np.argmax(extent))
        other_axes = [idx for idx in range(3) if idx != axis]

        radius = sample_float(self.radius_ratio, rng, "radius_ratio") * float(extent[other_axes].mean())
        segment = sample_float(self.segment_ratio, rng, "segment_ratio") * float(extent[axis])
        offset = sample_float(self.center_offset_ratio, rng, "center_offset_ratio") * float(extent[axis])
        segment_center = float(center[axis] + offset)
        radial = centroids[:, other_axes] - center[other_axes]
        radial_dist = np.linalg.norm(radial, axis=1)
        axial = np.abs(centroids[:, axis] - segment_center)
        mask = (radial_dist <= radius) & (axial <= 0.5 * segment)
        idx = np.flatnonzero(mask)
        if idx.shape[0] < self.min_triangles:
            return self._empty_result({"empty_reason": "axis_selection_too_small", "input_face_count": input_faces})
        out = submesh_from_triangle_indices(verts, tris, idx)
        aux = {
            "axis": axis,
            "radius": float(radius),
            "segment": float(segment),
            "segment_center": float(segment_center),
            "selected_surface_area": float(areas[idx].sum()),
            "input_face_count": input_faces,
            "working_face_count": int(tris.shape[0]),
            "mesh_simplified_for_constraint": bool(simplified),
        }
        return self._single_component_result(out, aux)
