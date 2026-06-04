from __future__ import annotations

from typing import Optional

from .hull_extractors import NormalSimilarityExtractor
from .patch_hull_base import BasePatchHullConstraint


class SmoothPatchHullConstraint(BasePatchHullConstraint):
    display_name = "Smooth Patch Hull"

    def __init__(
        self,
        normal_threshold: float = 0.90,
        surface_area_ratio=0.22,
        max_patch_surface_area_ratio=None,
        max_input_faces: Optional[int] = 2200,
        contiguous: bool = True,
        **kwargs,
    ):
        if contiguous or max_patch_surface_area_ratio is None:
            max_patch_surface_area_ratio = surface_area_ratio
        extractor = NormalSimilarityExtractor(normal_threshold=float(normal_threshold))
        super().__init__(
            surface_area_ratio=surface_area_ratio,
            max_patch_surface_area_ratio=max_patch_surface_area_ratio,
            max_input_faces=max_input_faces,
            extractor=extractor,
            **kwargs,
        )
        self.normal_threshold = float(normal_threshold)
        self.contiguous = bool(contiguous)

    @classmethod
    def gallery_variants(cls):
        return (
            ("strict", {"normal_threshold": 0.95, "surface_area_ratio": 0.16, "max_input_faces": 1800}),
            ("balanced", {"normal_threshold": 0.90, "surface_area_ratio": 0.24, "max_input_faces": 2200}),
            ("loose", {"normal_threshold": 0.84, "surface_area_ratio": 0.34, "max_input_faces": 2600}),
        )
