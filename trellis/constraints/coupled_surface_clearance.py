from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import open3d as o3d

from .base import ConstraintComponent, ConstraintResult, GeometryConstraint
from .avoidance_base import build_surface_clearance_aabb
from .layout_avoidance import LayoutAvoidanceConstraint
from .planar_patch_hull import PlanarPatchHullConstraint
from .section_crop_hull import SectionCropHullConstraint
from .support_patch_hull import SupportPatchHullConstraint
from .common import (
    choose_nonempty_components,
    connected_components_3d,
    dilate_binary_mask,
    sample_float,
    voxel_mask_to_mesh,
    voxelize_mesh_surface,
)


class CoupledSurfaceClearanceConstraint(GeometryConstraint):
    family_group = "coupled"
    display_name = "Coupled Surface + Clearance"

    def __init__(
        self,
        source_mode: str = "planar",
        depth_ratio: Sequence[float] = (0.12, 0.26),
        lateral_expand_ratio: Sequence[float] = (0.08, 0.20),
        pair_split_ratio: Sequence[float] = (0.10, 0.24),
        split_probability: float = 0.70,
        fallback_to_layout: bool = True,
    ):
        self.source_mode = str(source_mode).lower()
        self.depth_ratio = depth_ratio
        self.lateral_expand_ratio = lateral_expand_ratio
        self.pair_split_ratio = pair_split_ratio
        self.split_probability = float(np.clip(split_probability, 0.0, 1.0))
        self.fallback_to_layout = bool(fallback_to_layout)
        self._planar = PlanarPatchHullConstraint(max_input_faces=1800)
        self._support = SupportPatchHullConstraint(max_input_faces=1800)
        self._section = SectionCropHullConstraint(mode_weights={"half": 0.0, "quarter": 0.0, "slab": 1.0})
        self._layout = LayoutAvoidanceConstraint(num_layouts=(1, 2), num_detail_boxes=(0, 0), max_boxes=2)

    @classmethod
    def gallery_variants(cls):
        return (
            ("planar", {"source_mode": "planar"}),
            ("support", {"source_mode": "support"}),
            ("section", {"source_mode": "section", "split_probability": 0.85}),
        )

    def _source_candidates(self):
        ordered = []
        if self.source_mode == "support":
            ordered = [self._support, self._planar, self._section]
        elif self.source_mode == "section":
            ordered = [self._section, self._planar, self._support]
        else:
            ordered = [self._planar, self._support, self._section]
        return ordered

    def _source_patch(self, mesh, rng, context):
        for constraint in self._source_candidates():
            result = constraint.apply(mesh, rng=rng, context=context)
            if result.mesh is not None and result.mesh.has_vertices() and len(result.mesh.vertices) > 0:
                return result
        return self._section.apply(mesh, rng=rng, context=context)

    def _shift_mask(self, mask: np.ndarray, axis: int, delta: int) -> np.ndarray:
        out = np.zeros_like(mask, dtype=bool)
        if delta == 0:
            out |= mask
            return out
        src = [slice(None), slice(None), slice(None)]
        dst = [slice(None), slice(None), slice(None)]
        if delta > 0:
            src[axis] = slice(0, -delta)
            dst[axis] = slice(delta, None)
        else:
            delta = -delta
            src[axis] = slice(delta, None)
            dst[axis] = slice(0, -delta)
        out[tuple(dst)] = mask[tuple(src)]
        return out

    def _extrude_component_mask(
        self,
        component_mask: np.ndarray,
        near_field: np.ndarray,
        axis: int,
        sign: float,
        depth_steps: int,
        lateral_steps: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        base = dilate_binary_mask(component_mask, steps=max(1, lateral_steps // 4), connectivity=26)
        direction = 1 if float(sign) >= 0.0 else -1
        out = np.zeros_like(base, dtype=bool)
        for step in range(1, max(2, depth_steps) + 1):
            out |= self._shift_mask(base, axis, direction * step)
        out = dilate_binary_mask(out, steps=max(1, lateral_steps // 5), connectivity=26)
        out &= near_field

        if rng.random() < self.split_probability:
            split_axes = [idx for idx in range(3) if idx != axis]
            coords = np.argwhere(out)
            if coords.shape[0] > 0:
                split_axis = int(split_axes[int(np.argmax(np.ptp(coords, axis=0)[split_axes]))])
                values = coords[:, split_axis].astype(np.float32)
                lo = float(values.min())
                hi = float(values.max())
                span = hi - lo
                if span > 4.0:
                    gap = max(1.0, float(np.ceil(sample_float(self.pair_split_ratio, rng, "pair_split_ratio", minimum=1e-4) * span)))
                    if span > 2.5 * gap:
                        center = 0.5 * (lo + hi)
                        keep = (values <= center - gap) | (values >= center + gap)
                        split_mask = np.zeros_like(out, dtype=bool)
                        kept = coords[keep]
                        if kept.shape[0] > 0:
                            split_mask[kept[:, 0], kept[:, 1], kept[:, 2]] = True
                            out = split_mask
        return out

    def _fallback_result(self, mesh, rng, context, reason: str, hull_source=None) -> ConstraintResult:
        if hull_source is None or hull_source.mesh is None or not hull_source.mesh.has_vertices() or len(hull_source.mesh.vertices) == 0:
            hull_source = self._section.apply(mesh, rng=rng, context=context)
        layout = self._layout.apply(mesh, rng=rng, context=context)
        if layout.mesh is None or not layout.mesh.has_vertices() or len(layout.mesh.vertices) == 0:
            return self._empty_result({"empty_reason": reason})
        hull_component = hull_source.components[0] if getattr(hull_source, "components", None) else ConstraintComponent(
            name=self.__class__.__name__ + "HullFallback",
            tag="hull",
            mesh=hull_source.mesh,
            aux=dict(hull_source.aux or {}),
        )
        avoidance_component = layout.components[0] if layout.components else ConstraintComponent(
            name=self.__class__.__name__ + "AvoidanceFallback",
            tag="avoidance",
            mesh=layout.mesh,
            aux=dict(layout.aux or {}),
        )
        aux = {"family": "coupled_surface_clearance", "source_mode": self.source_mode, "coupled_fallback": reason}
        return self._composite_result([hull_component, avoidance_component], aux)

    def apply(self, mesh: o3d.geometry.TriangleMesh, rng: Optional[np.random.Generator] = None, context: Optional[dict] = None) -> ConstraintResult:
        rng = rng or np.random.default_rng()
        source = self._source_patch(mesh, rng, context)
        if source.mesh is None or not source.mesh.has_vertices() or len(source.mesh.vertices) == 0:
            return self._fallback_result(mesh, rng, context, "no_source_patch", hull_source=source)

        depth_ratio = sample_float(self.depth_ratio, rng, "depth_ratio", minimum=1e-4)
        lateral_expand_ratio = sample_float(self.lateral_expand_ratio, rng, "lateral_expand_ratio", minimum=1e-4)
        built = build_surface_clearance_aabb(
            mesh,
            source.mesh,
            depth_ratio=depth_ratio,
            lateral_expand_ratio=lateral_expand_ratio,
        )
        if built is None:
            return self._fallback_result(mesh, rng, context, "clearance_box_failed", hull_source=source)

        _, _, aux = built
        occupied = self._layout._occupied_grid(mesh)
        axis = int(aux.get("axis", 1))
        source_extent = np.maximum(np.asarray(mesh.get_max_bound()) - np.asarray(mesh.get_min_bound()), 1e-4)
        near_steps = max(self._layout._clearance_voxels() + 1, int(np.ceil(depth_ratio * self._layout.sampling_resolution * float(source_extent.mean()))))
        near_field = self._layout._near_field_empty_mask(
            occupied,
            min_steps=self._layout._clearance_voxels(),
            max_steps=max(2, near_steps),
        )
        patch_surface = voxelize_mesh_surface(source.mesh, self._layout.sampling_resolution)
        lateral_steps = max(2, int(np.ceil(lateral_expand_ratio * self._layout.sampling_resolution * float(source_extent.mean()))))
        depth_steps = max(1, int(np.ceil(depth_ratio * self._layout.sampling_resolution * float(source_extent.mean()))))
        component_masks = choose_nonempty_components(connected_components_3d(patch_surface), min_size=6)
        if not component_masks:
            component_masks = [np.argwhere(patch_surface)]

        selected_masks = []
        sign = float(aux.get("sign", 1.0))
        for component in component_masks[: self._layout.max_boxes]:
            comp_mask = np.zeros_like(patch_surface, dtype=bool)
            comp_mask[component[:, 0], component[:, 1], component[:, 2]] = True
            extruded = self._extrude_component_mask(
                component_mask=comp_mask,
                near_field=near_field,
                axis=axis,
                sign=sign,
                depth_steps=depth_steps,
                lateral_steps=lateral_steps,
                rng=rng,
            )
            if extruded.any():
                selected_masks.append(extruded)

        if not selected_masks:
            return self._fallback_result(mesh, rng, context, "clearance_box_invalid", hull_source=source)
        union_mask = np.zeros_like(occupied, dtype=bool)
        for mask in selected_masks:
            union_mask |= mask

        hull_component = source.components[0] if source.components else ConstraintComponent(
            name=source.__class__.__name__,
            tag="hull",
            mesh=source.mesh,
            aux=source.aux or {},
        )
        avoidance_component = ConstraintComponent(
            name=f"{self.__class__.__name__}Avoidance",
            tag="avoidance",
            mesh=voxel_mask_to_mesh(union_mask, resolution=self._layout.sampling_resolution),
            aux={**aux, "voxel_count": int(union_mask.sum())},
        )
        return self._composite_result(
            [hull_component, avoidance_component],
            {
                "family": "coupled_surface_clearance",
                "source_mode": self.source_mode,
                "box_count": int(len(selected_masks)),
                "split_requested": bool(len(selected_masks) > 1),
            },
        )
