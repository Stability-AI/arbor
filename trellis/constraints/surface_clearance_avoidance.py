from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import open3d as o3d

from .avoidance_base import BaseAvoidanceConstraint, build_surface_clearance_aabb
from .base import ConstraintResult
from .planar_patch_hull import PlanarPatchHullConstraint
from .support_patch_hull import SupportPatchHullConstraint
from .layout_avoidance import LayoutAvoidanceConstraint
from .common import choose_nonempty_components, connected_components_3d, dilate_binary_mask, sample_float, voxelize_mesh_surface


class SurfaceClearanceAvoidanceConstraint(BaseAvoidanceConstraint):
    display_name = "Surface Clearance Avoidance"

    def __init__(
        self,
        source_mode: str = "planar",
        depth_ratio: Sequence[float] = (0.12, 0.26),
        lateral_expand_ratio: Sequence[float] = (0.08, 0.20),
        segment_probability: float = 0.80,
        segment_gap_ratio: Sequence[float] = (0.04, 0.12),
        fallback_to_layout: bool = True,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.source_mode = str(source_mode).lower()
        self.depth_ratio = depth_ratio
        self.lateral_expand_ratio = lateral_expand_ratio
        self.segment_probability = float(np.clip(segment_probability, 0.0, 1.0))
        self.segment_gap_ratio = segment_gap_ratio
        self.fallback_to_layout = bool(fallback_to_layout)
        self._planar = PlanarPatchHullConstraint(max_input_faces=1400)
        self._support = SupportPatchHullConstraint(max_input_faces=1400)
        self._layout = LayoutAvoidanceConstraint(num_layouts=(1, 1), num_detail_boxes=(0, 0), max_boxes=1)

    @classmethod
    def gallery_variants(cls):
        return (
            ("planar", {"source_mode": "planar", "max_boxes": 1}),
            ("support", {"source_mode": "support", "max_boxes": 1}),
            ("deep", {"source_mode": "planar", "depth_ratio": (0.28, 0.46), "lateral_expand_ratio": (0.22, 0.42)}),
        )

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

    def _extrude_patch_mask(
        self,
        patch_surface: np.ndarray,
        near_field: np.ndarray,
        axis: int,
        sign: float,
        depth_steps: int,
        lateral_steps: int,
    ) -> np.ndarray:
        base = dilate_binary_mask(patch_surface, steps=max(1, lateral_steps // 4), connectivity=26)
        out = np.zeros_like(base, dtype=bool)
        direction = 1 if float(sign) >= 0.0 else -1
        for step in range(1, max(2, depth_steps) + 1):
            out |= self._shift_mask(base, axis, direction * step)
        out = dilate_binary_mask(out, steps=max(1, lateral_steps // 5), connectivity=26)
        return out & near_field

    def _source_patch(self, mesh, rng, context):
        if self.source_mode == "support":
            result = self._support.apply(mesh, rng=rng, context=context)
            if result.mesh is not None and result.mesh.has_vertices() and len(result.mesh.vertices) > 0:
                return result
        result = self._planar.apply(mesh, rng=rng, context=context)
        if result.mesh is not None and result.mesh.has_vertices() and len(result.mesh.vertices) > 0:
            return result
        return self._support.apply(mesh, rng=rng, context=context)

    def _fallback(self, mesh, rng, context, reason: str) -> ConstraintResult:
        if not self.fallback_to_layout:
            return self._empty_result({"empty_reason": reason})
        out = self._layout.apply(mesh, rng=rng, context=context)
        aux = dict(out.aux or {})
        aux["surface_clearance_fallback"] = reason
        return ConstraintResult(mesh=out.mesh, aux=aux, components=out.components)

    def apply(self, mesh: o3d.geometry.TriangleMesh, rng: Optional[np.random.Generator] = None, context: Optional[dict] = None):
        rng = rng or np.random.default_rng()
        patch = self._source_patch(mesh, rng, context)
        if patch.mesh is None or not patch.mesh.has_vertices() or len(patch.mesh.vertices) == 0:
            return self._fallback(mesh, rng, context, "no_source_patch")
        depth_ratio = sample_float(self.depth_ratio, rng, "depth_ratio", minimum=1e-4)
        lateral_expand_ratio = sample_float(self.lateral_expand_ratio, rng, "lateral_expand_ratio", minimum=1e-4)
        built = build_surface_clearance_aabb(
            mesh,
            patch.mesh,
            depth_ratio=depth_ratio,
            lateral_expand_ratio=lateral_expand_ratio,
        )
        if built is None:
            return self._fallback(mesh, rng, context, "clearance_box_failed")
        _, _, aux = built
        occupied = self._occupied_grid(mesh)
        axis = int(aux.get("axis", 1))
        source_extent = np.maximum(np.asarray(mesh.get_max_bound()) - np.asarray(mesh.get_min_bound()), 1e-4)
        near_steps = max(self._clearance_voxels() + 1, int(np.ceil(depth_ratio * self.sampling_resolution * float(source_extent.mean()))))
        near_field = self._near_field_empty_mask(occupied, min_steps=self._clearance_voxels(), max_steps=max(2, near_steps))
        patch_surface = voxelize_mesh_surface(patch.mesh, self.sampling_resolution)
        lateral_steps = max(2, int(np.ceil(lateral_expand_ratio * self.sampling_resolution * float(source_extent.mean()))))
        depth_steps = max(1, int(np.ceil(depth_ratio * self.sampling_resolution * float(source_extent.mean()))))
        sign = float(aux.get("sign", 1.0))
        components = choose_nonempty_components(connected_components_3d(patch_surface), min_size=6)
        if not components:
            components = [np.argwhere(patch_surface)]
        union_mask = np.zeros_like(near_field, dtype=bool)
        for component in components:
            comp_mask = np.zeros_like(patch_surface, dtype=bool)
            comp_mask[component[:, 0], component[:, 1], component[:, 2]] = True
            union_mask |= self._extrude_patch_mask(
                comp_mask,
                near_field=near_field,
                axis=axis,
                sign=sign,
                depth_steps=depth_steps,
                lateral_steps=lateral_steps,
            )
        if rng.random() < self.segment_probability:
            split_axes = [idx for idx in range(3) if idx != axis]
            split_axis = int(split_axes[int(np.argmax(source_extent[split_axes]))])
            coords = np.argwhere(union_mask)
            if coords.shape[0] > 0:
                coord_vals = coords[:, split_axis].astype(np.float32)
                lo = float(coord_vals.min())
                hi = float(coord_vals.max())
                span = hi - lo
                if span > 4.0:
                    gap = max(1.0, float(np.ceil(sample_float(self.segment_gap_ratio, rng, "segment_gap_ratio", minimum=1e-4) * span)))
                    if span > 2.5 * gap:
                        center = 0.5 * (lo + hi)
                        keep = (coord_vals <= center - gap) | (coord_vals >= center + gap)
                        segmented = np.zeros_like(union_mask, dtype=bool)
                        kept_coords = coords[keep]
                        if kept_coords.shape[0] > 0:
                            segmented[kept_coords[:, 0], kept_coords[:, 1], kept_coords[:, 2]] = True
                            union_mask = segmented
        if not union_mask.any():
            return self._fallback(mesh, rng, context, "clearance_box_invalid")
        payload = dict(aux)
        payload.update({"family": "surface_clearance", "source_mode": self.source_mode, "segment_count": int(1)})
        return self._result_from_voxel_mask(union_mask, aux=payload)
