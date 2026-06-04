from __future__ import annotations

from typing import Mapping, Optional, Sequence

import numpy as np
import open3d as o3d

from .avoidance_base import BaseAvoidanceConstraint
from .common import (
    canonical_bounds_from_grid,
    choose_nonempty_components,
    connected_components_3d,
    dilate_binary_mask,
    grid_bounds_from_canonical,
    normalize_weights,
    occupied_grid_bounds,
    sample_float,
    sample_int,
    sample_weighted_key,
)

LAYOUT_MODES = ("side_curtain", "top_cap", "bottom_guard", "corner_l", "u_frame", "corridor_pair", "accent_blob")


class LayoutAvoidanceConstraint(BaseAvoidanceConstraint):
    display_name = "Layout Avoidance"

    def __init__(
        self,
        num_layouts: Sequence[int] = (1, 2),
        num_detail_boxes: Sequence[int] = (0, 0),
        layout_mode_weights: Optional[Mapping[str, float]] = None,
        macro_thickness_ratio: Sequence[float] = (0.22, 0.42),
        macro_cover_ratio: Sequence[float] = (1.05, 1.70),
        attachment_gap: Sequence[float] = (0.02, 0.08),
        detail_size_ratio: Sequence[float] = (0.05, 0.18),
        detail_axis_scale_ratio: Sequence[float] = (0.65, 2.40),
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.num_layouts = num_layouts
        self.num_detail_boxes = num_detail_boxes
        self.layout_mode_weights = normalize_weights(
            layout_mode_weights,
            allowed=LAYOUT_MODES,
            default={
                "side_curtain": 0.34,
                "top_cap": 0.20,
                "bottom_guard": 0.16,
                "corner_l": 0.14,
                "u_frame": 0.10,
                "corridor_pair": 0.06,
                "accent_blob": 0.0,
            },
            name="layout_mode_weights",
        )
        self.macro_thickness_ratio = macro_thickness_ratio
        self.macro_cover_ratio = macro_cover_ratio
        self.attachment_gap = attachment_gap
        self.detail_size_ratio = detail_size_ratio
        self.detail_axis_scale_ratio = detail_axis_scale_ratio

    @classmethod
    def gallery_variants(cls):
        return (
            ("macro", {"num_layouts": (1, 2), "num_detail_boxes": (0, 0)}),
            ("mixed", {"num_layouts": (1, 2), "num_detail_boxes": (0, 1)}),
            ("busy", {"num_layouts": (2, 3), "num_detail_boxes": (1, 2)}),
        )

    def _face_box(self, bbox_min, bbox_max, axis, side, thickness, cover_a, cover_b, gap):
        min_bound = bbox_min.copy()
        max_bound = bbox_max.copy()
        other_axes = [idx for idx in range(3) if idx != axis]
        for cover_axis, cover_ratio in zip(other_axes, (cover_a, cover_b)):
            center = 0.5 * (bbox_min[cover_axis] + bbox_max[cover_axis])
            span = (bbox_max[cover_axis] - bbox_min[cover_axis]) * cover_ratio
            min_bound[cover_axis] = center - 0.5 * span
            max_bound[cover_axis] = center + 0.5 * span
        if side < 0:
            max_bound[axis] = bbox_min[axis] - gap
            min_bound[axis] = max_bound[axis] - thickness
        else:
            min_bound[axis] = bbox_max[axis] + gap
            max_bound[axis] = min_bound[axis] + thickness
        return min_bound, max_bound

    def _detail_box(self, bbox_min, bbox_max, center, extent, rng):
        axis = int(rng.integers(0, 3))
        side = -1 if int(rng.integers(0, 2)) == 0 else 1
        base = sample_float(self.detail_size_ratio, rng, "detail_size_ratio", minimum=1e-4) * float(extent.mean())
        scale = np.asarray(
            [sample_float(self.detail_axis_scale_ratio, rng, "detail_axis_scale_ratio", minimum=1e-4) for _ in range(3)],
            dtype=np.float32,
        )
        scale[axis] = max(scale[axis], sample_float(self.detail_axis_scale_ratio, rng, "detail_axis_scale_ratio", minimum=1e-4))
        half = 0.5 * base * scale
        detail_center = center.copy()
        gap = max(sample_float(self.attachment_gap, rng, "attachment_gap"), 1.0 / float(self.sampling_resolution))
        face_anchor = bbox_min[axis] if side < 0 else bbox_max[axis]
        detail_center[axis] = face_anchor + side * (gap + half[axis])
        other_axes = [idx for idx in range(3) if idx != axis]
        for other_axis in other_axes:
            span = 0.5 * extent[other_axis]
            jitter = float(rng.uniform(-0.95, 0.95)) * span
            detail_center[other_axis] = center[other_axis] + jitter
        return detail_center - half, detail_center + half, axis, float(side)

    def _bounds_mask(self, shape, min_bound, max_bound):
        mask = np.zeros(shape, dtype=bool)
        try:
            grid_min, grid_max = grid_bounds_from_canonical(min_bound, max_bound, shape[0])
        except Exception:
            return mask
        mask[
            int(grid_min[0]) : int(grid_max[0]) + 1,
            int(grid_min[1]) : int(grid_max[1]) + 1,
            int(grid_min[2]) : int(grid_max[2]) + 1,
        ] = True
        return mask

    def _pick_component_mask(self, mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        components = choose_nonempty_components(connected_components_3d(mask), min_size=8)
        if not components:
            return np.zeros_like(mask, dtype=bool)
        components.sort(key=lambda comp: int(comp.shape[0]), reverse=True)
        top_k = components[: min(3, len(components))]
        weights = np.asarray([comp.shape[0] for comp in top_k], dtype=np.float64)
        weights = weights / np.maximum(weights.sum(), 1e-8)
        chosen = top_k[int(rng.choice(len(top_k), p=weights))]
        out = np.zeros_like(mask, dtype=bool)
        out[chosen[:, 0], chosen[:, 1], chosen[:, 2]] = True
        return out

    def _axis_shell_region(
        self,
        shape,
        occ_min: np.ndarray,
        occ_max: np.ndarray,
        axis: int,
        side: float,
        cover_a: float,
        cover_b: float,
        band_voxels: int,
    ) -> np.ndarray:
        axis = int(axis)
        side = -1.0 if float(side) < 0.0 else 1.0
        mask = np.zeros(shape, dtype=bool)
        other_axes = [idx for idx in range(3) if idx != axis]
        spans = np.maximum(occ_max - occ_min + 1, 1)
        center = 0.5 * (occ_min + occ_max)
        bounds = []
        for cover_axis, cover_ratio in zip(other_axes, (cover_a, cover_b)):
            half_span = max(1.0, 0.5 * float(spans[cover_axis]) * float(cover_ratio))
            lo = int(np.floor(center[cover_axis] - half_span))
            hi = int(np.ceil(center[cover_axis] + half_span))
            bounds.append((max(0, lo), min(shape[cover_axis] - 1, hi)))
        if side < 0:
            lo = max(0, int(occ_min[axis]) - int(band_voxels))
            hi = min(shape[axis] - 1, int(occ_min[axis]) + 1)
        else:
            lo = max(0, int(occ_max[axis]) - 1)
            hi = min(shape[axis] - 1, int(occ_max[axis]) + int(band_voxels))
        slices = [slice(None), slice(None), slice(None)]
        slices[axis] = slice(lo, hi + 1)
        for cover_axis, (blo, bhi) in zip(other_axes, bounds):
            slices[cover_axis] = slice(blo, bhi + 1)
        mask[tuple(slices)] = True
        return mask

    def _blob_mask(
        self,
        near_field: np.ndarray,
        occ_min: np.ndarray,
        occ_max: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        coords = np.argwhere(near_field)
        if coords.size == 0:
            return np.zeros_like(near_field, dtype=bool)
        center = 0.5 * (occ_min + occ_max)
        dists = np.linalg.norm(coords - center[None, :], axis=1)
        order = np.argsort(dists, kind="mergesort")
        top = coords[order[: max(8, min(len(order), 1024))]]
        seed = top[int(rng.integers(0, top.shape[0]))]
        radius = max(1, int(rng.integers(1, 4)))
        mask = np.zeros_like(near_field, dtype=bool)
        for coord in top:
            if np.linalg.norm(coord - seed) <= float(radius):
                mask[tuple(coord.tolist())] = True
        mask = dilate_binary_mask(mask, steps=max(1, radius // 2), connectivity=26) & near_field
        return mask

    def apply(self, mesh: o3d.geometry.TriangleMesh, rng: Optional[np.random.Generator] = None, context: Optional[dict] = None):
        if mesh is None:
            return self._empty_result()
        rng = rng or np.random.default_rng()
        occupied = self._occupied_grid(mesh)
        occ_grid_min, occ_grid_max = occupied_grid_bounds(occupied)
        bbox_min, bbox_max = canonical_bounds_from_grid(occ_grid_min, occ_grid_max, self.sampling_resolution)
        extent = np.maximum(bbox_max - bbox_min, 1e-4)
        shell_inner = max(self._clearance_voxels(), 0)
        shell_outer = shell_inner + max(2, int(np.ceil(0.10 * float(self.sampling_resolution) * float(extent.mean()))))
        near_field = self._near_field_empty_mask(occupied, min_steps=shell_inner, max_steps=shell_outer)

        candidates = []
        num_layouts = sample_int(self.num_layouts, rng, "num_layouts", minimum=1)
        num_detail_boxes = sample_int(self.num_detail_boxes, rng, "num_detail_boxes", minimum=0)
        for _ in range(num_layouts):
            mode = sample_weighted_key(self.layout_mode_weights, rng)
            cover_a = sample_float(self.macro_cover_ratio, rng, "macro_cover_ratio")
            cover_b = sample_float(self.macro_cover_ratio, rng, "macro_cover_ratio")
            band_voxels = max(
                2,
                int(
                    np.ceil(
                        sample_float(self.macro_thickness_ratio, rng, "macro_thickness_ratio")
                        * float(self.sampling_resolution)
                        * float(extent.mean())
                    )
                ),
            )
            if mode == "side_curtain":
                axis = int(rng.choice(np.asarray([0, 2], dtype=np.int64)))
                side = -1 if int(rng.integers(0, 2)) == 0 else 1
                candidates.append(self._axis_shell_region(occupied.shape, occ_grid_min, occ_grid_max, axis, side, cover_a, cover_b, band_voxels))
            elif mode == "top_cap":
                candidates.append(self._axis_shell_region(occupied.shape, occ_grid_min, occ_grid_max, 1, 1.0, 1.05 * cover_a, 1.05 * cover_b, band_voxels))
            elif mode == "bottom_guard":
                candidates.append(self._axis_shell_region(occupied.shape, occ_grid_min, occ_grid_max, 1, -1.0, cover_a, cover_b, band_voxels))
            elif mode == "corner_l":
                side_x = -1 if int(rng.integers(0, 2)) == 0 else 1
                side_z = -1 if int(rng.integers(0, 2)) == 0 else 1
                candidates.append(
                    self._axis_shell_region(occupied.shape, occ_grid_min, occ_grid_max, 0, float(side_x), 1.0, cover_b, band_voxels)
                    | self._axis_shell_region(occupied.shape, occ_grid_min, occ_grid_max, 2, float(side_z), cover_a, 1.0, band_voxels)
                )
            elif mode == "u_frame":
                candidates.append(
                    self._axis_shell_region(occupied.shape, occ_grid_min, occ_grid_max, 0, -1.0, 1.0, cover_b, band_voxels)
                    | self._axis_shell_region(occupied.shape, occ_grid_min, occ_grid_max, 0, 1.0, 1.0, cover_b, band_voxels)
                    | self._axis_shell_region(occupied.shape, occ_grid_min, occ_grid_max, 2, 1.0, cover_a, 1.0, band_voxels)
                )
            elif mode == "corridor_pair":
                axis = int(rng.choice(np.asarray([0, 2], dtype=np.int64)))
                candidates.append(
                    self._axis_shell_region(occupied.shape, occ_grid_min, occ_grid_max, axis, -1.0, cover_a, cover_b, band_voxels)
                    | self._axis_shell_region(occupied.shape, occ_grid_min, occ_grid_max, axis, 1.0, cover_a, cover_b, band_voxels)
                )
            else:
                candidates.append(self._blob_mask(near_field, occ_grid_min, occ_grid_max, rng))

        for _ in range(num_detail_boxes):
            candidates.append(self._blob_mask(near_field, occ_grid_min, occ_grid_max, rng))

        selected_masks = []
        for region_mask in candidates:
            candidate_mask = near_field & region_mask
            chosen_mask = self._pick_component_mask(candidate_mask, rng)
            if chosen_mask.any():
                expanded = dilate_binary_mask(chosen_mask, steps=1, connectivity=26) & near_field
                selected_masks.append(expanded)

        if not selected_masks:
            fallback_specs = ((0, -1.0), (0, 1.0), (2, -1.0), (2, 1.0), (1, 1.0))
            fallback_masks = []
            fallback_band = max(2, int(np.ceil(0.12 * float(self.sampling_resolution) * float(extent.mean()))))
            for axis, side in fallback_specs:
                region_mask = self._axis_shell_region(occupied.shape, occ_grid_min, occ_grid_max, axis, side, 0.95, 0.95, fallback_band)
                chosen_mask = self._pick_component_mask(near_field & region_mask, rng)
                if chosen_mask.any():
                    fallback_masks.append(dilate_binary_mask(chosen_mask, steps=1, connectivity=26) & near_field)
            for _ in range(2):
                chosen_mask = self._pick_component_mask(self._blob_mask(near_field, occ_grid_min, occ_grid_max, rng), rng)
                if chosen_mask.any():
                    fallback_masks.append(dilate_binary_mask(chosen_mask, steps=1, connectivity=26) & near_field)
            selected_masks = fallback_masks

        if not selected_masks:
            return self._empty_result({"empty_reason": "no_near_field_layout"})

        union_mask = np.zeros_like(occupied, dtype=bool)
        for mask in selected_masks:
            union_mask |= mask
        aux = {
            "family": "layout",
            "requested_layouts": int(num_layouts),
            "candidate_count": int(len(candidates)),
            "layout_region_count": int(len(selected_masks)),
        }
        return self._result_from_voxel_mask(union_mask, aux=aux)
