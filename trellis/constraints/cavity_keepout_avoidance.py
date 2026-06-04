from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import open3d as o3d

from .avoidance_base import BaseAvoidanceConstraint, component_boxes_to_canonical, local_free_space_components
from .base import ConstraintResult
from .common import choose_nonempty_components, component_touch_faces, sample_float
from .free_space_component_avoidance import FreeSpaceComponentAvoidanceConstraint


class CavityKeepoutAvoidanceConstraint(BaseAvoidanceConstraint):
    display_name = "Cavity Keepout Avoidance"

    def __init__(
        self,
        local_margin_ratio: Sequence[float] = (0.04, 0.12),
        min_component_voxels: int = 24,
        fallback_to_free_space: bool = True,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.local_margin_ratio = local_margin_ratio
        self.min_component_voxels = max(8, int(min_component_voxels))
        self.fallback_to_free_space = bool(fallback_to_free_space)
        self._fallback_free = FreeSpaceComponentAvoidanceConstraint(max_boxes=self.max_boxes)

    @classmethod
    def gallery_variants(cls):
        return (
            ("tight", {"local_margin_ratio": (0.03, 0.06), "max_boxes": 1}),
            ("open-cavity", {"local_margin_ratio": (0.05, 0.10), "max_boxes": 2}),
            ("large", {"local_margin_ratio": (0.08, 0.14), "max_boxes": 3}),
        )

    def _fallback(self, mesh, rng, context, reason: str) -> ConstraintResult:
        if not self.fallback_to_free_space:
            return self._empty_result({"empty_reason": reason})
        out = self._fallback_free.apply(mesh, rng=rng, context=context)
        aux = dict(out.aux or {})
        aux["cavity_keepout_fallback"] = reason
        return ConstraintResult(mesh=out.mesh, aux=aux, components=out.components)

    def apply(self, mesh: o3d.geometry.TriangleMesh, rng: Optional[np.random.Generator] = None, context: Optional[dict] = None):
        rng = rng or np.random.default_rng()
        occupied = self._occupied_grid(mesh)
        margin_ratio = sample_float(self.local_margin_ratio, rng, "local_margin_ratio", minimum=1e-4)
        components, grid_min, grid_max = local_free_space_components(mesh, occupied, margin_ratio=margin_ratio)
        components = choose_nonempty_components(components, min_size=self.min_component_voxels)
        local_shape = tuple((grid_max - grid_min + 1).tolist())
        candidates = []
        for component in components:
            touches = component_touch_faces(component, local_shape)
            if len(touches) <= 1:
                candidates.append((component, touches))
        if not candidates:
            return self._fallback(mesh, rng, context, "no_cavity_like_component")
        candidates.sort(key=lambda item: item[0].shape[0], reverse=True)
        chosen, touches = candidates[0]
        aabbs = component_boxes_to_canonical([chosen], grid_origin=grid_min, resolution=self.sampling_resolution, max_boxes=self.max_boxes)
        valid = self._filter_candidate_aabbs(occupied, aabbs)
        if not valid:
            return self._fallback(mesh, rng, context, "cavity_boxes_invalid")
        return self._result_from_aabbs(valid, {"family": "cavity_keepout", "touch_faces": sorted(touches)})
