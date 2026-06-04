from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import open3d as o3d

from .avoidance_base import BaseAvoidanceConstraint
from .common import canonical_center_and_extent, mesh_bounds, sample_float


class BetweenSupportsAvoidanceConstraint(BaseAvoidanceConstraint):
    display_name = "Between Supports Avoidance"

    def __init__(
        self,
        lower_height_ratio: Sequence[float] = (0.18, 0.40),
        width_ratio: Sequence[float] = (0.28, 0.52),
        depth_ratio: Sequence[float] = (0.45, 0.80),
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.lower_height_ratio = lower_height_ratio
        self.width_ratio = width_ratio
        self.depth_ratio = depth_ratio

    @classmethod
    def gallery_variants(cls):
        return (
            ("narrow-gap", {"width_ratio": (0.22, 0.34), "depth_ratio": (0.40, 0.60)}),
            ("balanced", {"width_ratio": (0.32, 0.46), "depth_ratio": (0.50, 0.72)}),
            ("broad-gap", {"width_ratio": (0.44, 0.60), "depth_ratio": (0.60, 0.88)}),
        )

    def apply(self, mesh: o3d.geometry.TriangleMesh, rng: Optional[np.random.Generator] = None, context: Optional[dict] = None):
        rng = rng or np.random.default_rng()
        occupied = self._occupied_grid(mesh)
        bbox_min, bbox_max = mesh_bounds(mesh)
        center, extent = canonical_center_and_extent(mesh)
        horizontal_axes = [0, 2]
        split_axis = horizontal_axes[int(np.argmax(extent[horizontal_axes]))]
        span_axis = horizontal_axes[1] if split_axis == horizontal_axes[0] else horizontal_axes[0]

        lower_height = sample_float(self.lower_height_ratio, rng, "lower_height_ratio", minimum=1e-4) * float(extent[1])
        width = sample_float(self.width_ratio, rng, "width_ratio", minimum=1e-4) * float(extent[split_axis])
        depth = sample_float(self.depth_ratio, rng, "depth_ratio", minimum=1e-4) * float(extent[span_axis])

        min_bound = bbox_min.copy()
        max_bound = bbox_max.copy()
        min_bound[1] = bbox_min[1] - 0.01
        max_bound[1] = min_bound[1] + lower_height
        min_bound[split_axis] = center[split_axis] - 0.5 * width
        max_bound[split_axis] = center[split_axis] + 0.5 * width
        min_bound[span_axis] = center[span_axis] - 0.5 * depth
        max_bound[span_axis] = center[span_axis] + 0.5 * depth

        valid = self._filter_candidate_aabbs(occupied, [(min_bound, max_bound)])
        return self._result_from_aabbs(valid, {"family": "between_supports", "split_axis": int(split_axis)})
