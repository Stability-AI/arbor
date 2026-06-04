from __future__ import annotations

from collections import deque
from typing import Optional, Sequence

import numpy as np
import open3d as o3d

from .avoidance_base import BaseAvoidanceConstraint, choose_component_by_volume, local_free_space_components
from .base import ConstraintResult
from .common import choose_nonempty_components, connected_components_3d, dilate_binary_mask, sample_float, sample_int
from .layout_avoidance import LayoutAvoidanceConstraint


class InvertedCarvingAvoidanceConstraint(BaseAvoidanceConstraint):
    display_name = "Inverted Carving Avoidance"

    def __init__(
        self,
        local_margin_ratio: Sequence[float] = (0.04, 0.12),
        num_seeds: Sequence[int] = (3, 20),
        target_voxels: Sequence[int] = (96, 480),
        radius_voxels: Sequence[int] = (2, 9),
        min_component_voxels: int = 96,
        fallback_to_layout: bool = True,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.local_margin_ratio = local_margin_ratio
        self.num_seeds = num_seeds
        self.target_voxels = target_voxels
        self.radius_voxels = radius_voxels
        self.min_component_voxels = max(16, int(min_component_voxels))
        self.fallback_to_layout = bool(fallback_to_layout)
        self._layout = LayoutAvoidanceConstraint(num_layouts=(1, 2), num_detail_boxes=(0, 2), max_boxes=self.max_boxes)

    @classmethod
    def gallery_variants(cls):
        return (
            ("few", {"num_seeds": (3, 5), "target_voxels": (96, 220)}),
            ("mixed", {"num_seeds": (6, 10), "target_voxels": (120, 320)}),
            ("busy", {"num_seeds": (10, 20), "target_voxels": (180, 480)}),
        )

    def _fallback(self, mesh, rng, context, reason: str) -> ConstraintResult:
        if not self.fallback_to_layout:
            return self._empty_result({"empty_reason": reason})
        out = self._layout.apply(mesh, rng=rng, context=context)
        aux = dict(out.aux or {})
        aux["inverted_carving_fallback"] = reason
        return ConstraintResult(mesh=out.mesh, aux=aux, components=out.components)

    def _grow_blob(self, component: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        coords = np.asarray(component, dtype=np.int32)
        if coords.shape[0] == 0:
            return coords
        local_min = coords.min(axis=0)
        local = coords - local_min[None, :]
        shape = local.max(axis=0) + 1
        mask = np.zeros(tuple(int(x) for x in shape.tolist()), dtype=bool)
        mask[local[:, 0], local[:, 1], local[:, 2]] = True

        seed_idx = int(rng.integers(0, local.shape[0]))
        seed = tuple(int(v) for v in local[seed_idx].tolist())
        radius = sample_int(self.radius_voxels, rng, "radius_voxels", minimum=1)
        target = sample_int(self.target_voxels, rng, "target_voxels", minimum=8)

        visited = np.zeros_like(mask, dtype=bool)
        queue = deque([(seed[0], seed[1], seed[2], 0)])
        visited[seed] = True
        out = []
        neighbors = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
        while queue and len(out) < target:
            x, y, z, depth = queue.popleft()
            out.append((x, y, z))
            if depth >= radius:
                continue
            for dx, dy, dz in neighbors:
                nx, ny, nz = x + dx, y + dy, z + dz
                if nx < 0 or ny < 0 or nz < 0 or nx >= mask.shape[0] or ny >= mask.shape[1] or nz >= mask.shape[2]:
                    continue
                if visited[nx, ny, nz] or (not mask[nx, ny, nz]):
                    continue
                visited[nx, ny, nz] = True
                queue.append((nx, ny, nz, depth + 1))
        if not out:
            return np.zeros((0, 3), dtype=np.int32)
        return np.asarray(out, dtype=np.int32) + local_min[None, :]

    def apply(self, mesh: o3d.geometry.TriangleMesh, rng: Optional[np.random.Generator] = None, context: Optional[dict] = None):
        rng = rng or np.random.default_rng()
        occupied = self._occupied_grid(mesh)
        margin_ratio = sample_float(self.local_margin_ratio, rng, "local_margin_ratio", minimum=1e-4)
        components, grid_min, grid_max = local_free_space_components(mesh, occupied, margin_ratio=margin_ratio)
        components = choose_nonempty_components(components, min_size=self.min_component_voxels)
        if not components:
            return self._fallback(mesh, rng, context, "no_free_components")

        seed_count = sample_int(self.num_seeds, rng, "num_seeds", minimum=1)
        local_shape = tuple(int(x) for x in (grid_max - grid_min + 1).tolist())
        carved_local = np.zeros(local_shape, dtype=bool)
        for _ in range(seed_count):
            chosen = choose_component_by_volume(components, rng)
            if chosen is None:
                continue
            blob = self._grow_blob(chosen, rng)
            if blob.shape[0] < 8:
                continue
            carved_local[blob[:, 0], blob[:, 1], blob[:, 2]] = True
        if not carved_local.any():
            return self._fallback(mesh, rng, context, "carved_regions_empty")
        free_local = np.zeros_like(carved_local, dtype=bool)
        for component in components:
            free_local[component[:, 0], component[:, 1], component[:, 2]] = True
        carved_local = dilate_binary_mask(carved_local, steps=1, connectivity=26) & free_local
        carved_components = choose_nonempty_components(
            connected_components_3d(carved_local),
            min_size=max(12, self.min_component_voxels // 6),
        )
        if carved_components:
            carved_components.sort(key=lambda comp: int(comp.shape[0]), reverse=True)
            keep_count = min(4, max(1, int(np.ceil(seed_count / 4.0))))
            filtered = np.zeros_like(carved_local, dtype=bool)
            for component in carved_components[:keep_count]:
                filtered[component[:, 0], component[:, 1], component[:, 2]] = True
            carved_local = dilate_binary_mask(filtered, steps=1, connectivity=26) & free_local
        if not carved_local.any():
            return self._fallback(mesh, rng, context, "carved_regions_invalid")
        return self._result_from_voxel_mask(
            carved_local,
            grid_origin=grid_min,
            aux={
                "family": "inverted_carving",
                "requested_seed_count": int(seed_count),
                "candidate_box_count": int(0),
            },
        )
