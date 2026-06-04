from __future__ import annotations

from typing import Any, Optional, Sequence, Union

import numpy as np
import open3d as o3d

from .base import ConstraintResult, GeometryConstraint
from .common import (
    filter_mesh_to_exterior_shell,
    filter_mesh_to_visible_faces,
    mesh_empty,
    sample_float,
    triangle_areas,
    triangle_arrays,
)
from .hull_extractors import PatchExtractor

RatioSpec = Union[float, Sequence[float]]


class BasePatchHullConstraint(GeometryConstraint):
    constraint_tag = "hull"
    family_group = "hull"
    display_name = "Patch Hull"
    extractor_cls = None

    def __init__(
        self,
        surface_area_ratio: RatioSpec = 0.3,
        max_patch_surface_area_ratio: RatioSpec = 0.15,
        max_input_faces: Optional[int] = None,
        use_exterior_shell: bool = False,
        use_visible_faces: bool = False,
        shell_resolution: int = 56,
        shell_dilation_steps: int = 1,
        visible_face_expansion_steps: int = 1,
        visible_view_scale: float = 2.4,
        extractor: Optional[PatchExtractor] = None,
        **extractor_kwargs: Any,
    ):
        if self.extractor_cls is None and extractor is None:
            raise ValueError("BasePatchHullConstraint requires extractor_cls or extractor")
        self.surface_area_ratio = surface_area_ratio
        self.max_patch_surface_area_ratio = max_patch_surface_area_ratio
        self.max_input_faces = None if max_input_faces is None else int(max_input_faces)
        self.use_exterior_shell = bool(use_exterior_shell)
        self.use_visible_faces = bool(use_visible_faces)
        self.shell_resolution = max(24, int(shell_resolution))
        self.shell_dilation_steps = max(0, int(shell_dilation_steps))
        self.visible_face_expansion_steps = max(0, int(visible_face_expansion_steps))
        self.visible_view_scale = float(max(1.2, visible_view_scale))
        self.extractor = extractor if extractor is not None else self.extractor_cls(**extractor_kwargs)

    @staticmethod
    def _subsample_mesh_faces(mesh: o3d.geometry.TriangleMesh, max_faces: int) -> o3d.geometry.TriangleMesh:
        verts = np.asarray(mesh.vertices)
        tris = np.asarray(mesh.triangles)
        if tris.shape[0] <= max_faces:
            return mesh
        idx = np.linspace(0, tris.shape[0] - 1, num=max_faces, dtype=np.int64)
        tris_sub = tris[idx]
        used = np.unique(tris_sub.reshape(-1))
        remap = np.full((verts.shape[0],), -1, dtype=np.int64)
        remap[used] = np.arange(used.shape[0], dtype=np.int64)
        out = o3d.geometry.TriangleMesh()
        out.vertices = o3d.utility.Vector3dVector(verts[used])
        out.triangles = o3d.utility.Vector3iVector(remap[tris_sub])
        return out

    def _sample_ratio(self, spec: RatioSpec, rng: np.random.Generator, name: str) -> float:
        return sample_float(spec, rng, name, minimum=0.0)

    def _prepare_mesh(self, mesh: o3d.geometry.TriangleMesh) -> tuple[o3d.geometry.TriangleMesh, bool, int]:
        input_faces = int(np.asarray(mesh.triangles).shape[0])
        max_faces = self.max_input_faces
        working = o3d.geometry.TriangleMesh(mesh)
        simplified = False
        if max_faces is None or input_faces <= max_faces:
            pass
        else:
            try:
                working = working.simplify_quadric_decimation(max_faces)
                simplified = True
            except Exception:
                working = self._subsample_mesh_faces(working, max_faces)
        working.remove_degenerate_triangles()
        working.remove_duplicated_triangles()
        working.remove_unreferenced_vertices()
        if self.use_visible_faces and not mesh_empty(working):
            visible_mesh, applied = filter_mesh_to_visible_faces(
                working,
                expansion_steps=self.visible_face_expansion_steps,
                view_scale=self.visible_view_scale,
            )
            if applied and not mesh_empty(visible_mesh):
                working = visible_mesh
        if self.use_exterior_shell and not mesh_empty(working):
            shell_mesh, applied = filter_mesh_to_exterior_shell(
                working,
                resolution=self.shell_resolution,
                dilation_steps=self.shell_dilation_steps,
            )
            if applied and not mesh_empty(shell_mesh):
                working = shell_mesh
        return working, simplified, input_faces

    def apply(
        self,
        mesh: o3d.geometry.TriangleMesh,
        rng: Optional[np.random.Generator] = None,
        context: Optional[dict] = None,
    ) -> ConstraintResult:
        mesh = o3d.geometry.TriangleMesh(mesh)
        mesh, simplified, input_faces = self._prepare_mesh(mesh)
        if mesh_empty(mesh):
            return self._empty_result({"input_face_count": input_faces})

        rng = rng or np.random.default_rng()
        surface_area_ratio = sample_float(self.surface_area_ratio, rng, "surface_area_ratio", minimum=1e-6)
        max_patch_surface_area_ratio = sample_float(
            self.max_patch_surface_area_ratio,
            rng,
            "max_patch_surface_area_ratio",
            minimum=1e-6,
        )
        max_patch_surface_area_ratio = min(max_patch_surface_area_ratio, surface_area_ratio)

        verts, tris = triangle_arrays(mesh)
        areas = triangle_areas(verts, tris)
        total_area = float(areas.sum())
        if total_area <= 0.0:
            return self._empty_result({"input_face_count": input_faces})

        patches = self.extractor.extract(
            mesh,
            surface_area_ratio,
            max_patch_surface_area_ratio,
            total_area,
            rng=rng,
        )
        if not patches:
            return self._empty_result({"input_face_count": input_faces})

        patch_areas = []
        for patch in patches:
            pv, pt = triangle_arrays(patch)
            patch_areas.append(float(triangle_areas(pv, pt).sum()))

        merged = self._merge_component_meshes([
            self._single_component_result(patch).components[0] for patch in patches if not mesh_empty(patch)
        ])
        aux = {
            "patch_count": len(patches),
            "patch_areas": patch_areas,
            "patches_surface_area": float(sum(patch_areas)),
            "total_surface_area": total_area,
            "surface_area_ratio": surface_area_ratio,
            "max_patch_surface_area_ratio": max_patch_surface_area_ratio,
            "input_face_count": input_faces,
            "working_face_count": int(tris.shape[0]),
            "mesh_simplified_for_constraint": simplified,
            "max_input_faces": self.max_input_faces,
        }
        return self._single_component_result(merged, aux)
