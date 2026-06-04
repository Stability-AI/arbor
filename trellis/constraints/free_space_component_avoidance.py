from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import open3d as o3d

from .avoidance_base import (
    BaseAvoidanceConstraint,
    choose_component_by_volume,
    component_boxes_to_canonical,
    local_free_space_components,
)
from .base import ConstraintResult
from .common import choose_nonempty_components, sample_float
from .layout_avoidance import LayoutAvoidanceConstraint


class FreeSpaceComponentAvoidanceConstraint(BaseAvoidanceConstraint):
    display_name = "Free Space Avoidance"

    def __init__(
        self,
        local_margin_ratio: Sequence[float] = (0.08, 0.18),
        min_component_voxels: int = 48,
        fallback_to_layout: bool = True,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.local_margin_ratio = local_margin_ratio
        self.min_component_voxels = max(8, int(min_component_voxels))
        self.fallback_to_layout = bool(fallback_to_layout)
        self._layout = LayoutAvoidanceConstraint(num_layouts=(1, 2), num_detail_boxes=(0, 0), max_boxes=self.max_boxes)

    @classmethod
    def gallery_variants(cls):
        return (
            ("tight", {"local_margin_ratio": (0.05, 0.09), "max_boxes": 1}),
            ("balanced", {"local_margin_ratio": (0.08, 0.14), "max_boxes": 2}),
            ("broad", {"local_margin_ratio": (0.12, 0.22), "max_boxes": 3}),
        )

    def _fallback(self, mesh, rng, context, reason: str) -> ConstraintResult:
        if not self.fallback_to_layout:
            return self._empty_result({"empty_reason": reason})
        out = self._layout.apply(mesh, rng=rng, context=context)
        aux = dict(out.aux or {})
        aux["free_space_fallback"] = reason
        return ConstraintResult(mesh=out.mesh, aux=aux, components=out.components)

    def apply(self, mesh: o3d.geometry.TriangleMesh, rng: Optional[np.random.Generator] = None, context: Optional[dict] = None):
        rng = rng or np.random.default_rng()
        occupied = self._occupied_grid(mesh)
        margin_ratio = sample_float(self.local_margin_ratio, rng, "local_margin_ratio", minimum=1e-4)
        components, grid_min, _ = local_free_space_components(mesh, occupied, margin_ratio=margin_ratio)
        components = choose_nonempty_components(components, min_size=self.min_component_voxels)
        if not components:
            return self._fallback(mesh, rng, context, "no_free_components")
        chosen = choose_component_by_volume(components, rng)
        if chosen is None:
            return self._fallback(mesh, rng, context, "component_selection_failed")
        aabbs = component_boxes_to_canonical([chosen], grid_origin=grid_min, resolution=self.sampling_resolution, max_boxes=self.max_boxes)
        valid = self._filter_candidate_aabbs(occupied, aabbs)
        if not valid:
            return self._fallback(mesh, rng, context, "free_space_boxes_invalid")
        return self._result_from_aabbs(valid, {"family": "free_space", "component_voxels": int(chosen.shape[0])})
