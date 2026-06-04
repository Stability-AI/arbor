from __future__ import annotations

from typing import Any, Sequence

from .layout_avoidance import LayoutAvoidanceConstraint


def _as_range(value: Any) -> tuple[int, int]:
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        seq = list(value)
        if len(seq) >= 2:
            lo = int(seq[0])
            hi = int(seq[1])
            return (min(lo, hi), max(lo, hi))
        if len(seq) == 1:
            v = int(seq[0])
            return (v, v)
    v = int(value)
    return (v, v)


class AvoidanceVolumeConstraint(LayoutAvoidanceConstraint):
    """Backward-compatible alias for the legacy avoidance constraint name."""

    def __init__(self, **kwargs):
        mapped = dict(kwargs)

        # Legacy configs frequently passed a total `num_boxes` range. The newer
        # layout sampler separates coarse macro layouts from optional detail
        # boxes, so map the old total-count knob into a conservative split.
        if "num_boxes" in mapped:
            box_lo, box_hi = _as_range(mapped.pop("num_boxes"))
            if "num_layouts" not in mapped:
                mapped["num_layouts"] = (1, max(1, min(3, box_hi)))
            if "num_detail_boxes" not in mapped:
                mapped["num_detail_boxes"] = (max(0, box_lo - 1), max(0, box_hi - 1))

        # Keep the most directly comparable attachment knob when present.
        if "face_attachment_range" in mapped and "attachment_gap" not in mapped:
            mapped["attachment_gap"] = mapped.pop("face_attachment_range")

        # These legacy knobs belonged to the old box-based sampler and no
        # longer map cleanly to the curated layout sampler. Drop them so merged
        # older configs remain loadable instead of failing at init time.
        for stale_key in (
            "aabbs",
            "size_range_xyz",
            "placement_strategy",
            "placement_strategy_weights",
            "shape_mode_weights",
            "shell_margin_range",
            "max_sampling_attempts",
            "macro_min_span_xyz",
            "macro_cover_ratio_range",
            "macro_thickness_range",
        ):
            mapped.pop(stale_key, None)

        super().__init__(**mapped)
