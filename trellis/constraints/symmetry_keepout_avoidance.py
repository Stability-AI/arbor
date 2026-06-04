from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import open3d as o3d

from .avoidance_base import BaseAvoidanceConstraint
from .common import canonical_center_and_extent, sample_float


class SymmetryKeepoutAvoidanceConstraint(BaseAvoidanceConstraint):
    display_name = "Symmetry Keepout Avoidance"

    def __init__(
        self,
        symmetry_axes: Sequence[int] = (0, 2),
        box_distance_ratio: Sequence[float] = (0.22, 0.42),
        box_size_ratio: Sequence[float] = (0.12, 0.26),
        vertical_cover_ratio: Sequence[float] = (0.35, 0.80),
        **kwargs,
    ):
        super().__init__(max_boxes=2, **kwargs)
        self.symmetry_axes = tuple(int(axis) for axis in symmetry_axes)
        self.box_distance_ratio = box_distance_ratio
        self.box_size_ratio = box_size_ratio
        self.vertical_cover_ratio = vertical_cover_ratio

    @classmethod
    def gallery_variants(cls):
        return (
            ("near", {"box_distance_ratio": (0.16, 0.26), "box_size_ratio": (0.10, 0.18)}),
            ("balanced", {"box_distance_ratio": (0.24, 0.36), "box_size_ratio": (0.14, 0.22)}),
            ("far", {"box_distance_ratio": (0.34, 0.46), "box_size_ratio": (0.18, 0.28)}),
        )

    def apply(self, mesh: o3d.geometry.TriangleMesh, rng: Optional[np.random.Generator] = None, context: Optional[dict] = None):
        rng = rng or np.random.default_rng()
        occupied = self._occupied_grid(mesh)
        center, extent = canonical_center_and_extent(mesh)
        axis = int(rng.choice(np.asarray(self.symmetry_axes, dtype=np.int64)))
        other_axes = [idx for idx in range(3) if idx != axis]
        distance = sample_float(self.box_distance_ratio, rng, "box_distance_ratio", minimum=1e-4) * float(extent[axis])
        size = sample_float(self.box_size_ratio, rng, "box_size_ratio", minimum=1e-4)
        vertical_cover = sample_float(self.vertical_cover_ratio, rng, "vertical_cover_ratio", minimum=1e-4)
        candidates = []
        for side in (-1.0, 1.0):
            box_center = center.copy()
            box_center[axis] += side * distance
            half = np.zeros((3,), dtype=np.float32)
            half[axis] = 0.5 * size * extent[axis]
            half[other_axes[0]] = 0.5 * size * extent[other_axes[0]]
            half[other_axes[1]] = 0.5 * vertical_cover * extent[other_axes[1]]
            candidates.append((box_center - half, box_center + half))
        valid = self._filter_candidate_aabbs(occupied, candidates)
        return self._result_from_aabbs(valid, {"family": "symmetry_keepout", "axis": int(axis)})
