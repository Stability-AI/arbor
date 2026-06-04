from __future__ import annotations

import importlib
from typing import Any, Dict, List

from .base import GeometryConstraint

CONSTRAINT_IMPORTS = {
    "ConstraintComponent": "base",
    "ConstraintResult": "base",
    "GeometryConstraint": "base",
    "HullConstraint": "hull",
    "RandomPatchHullConstraint": "random_patch_hull",
    "SmoothPatchHullConstraint": "smooth_patch_hull",
    "PartSegmentHullConstraint": "parts_hull",
    "SectionCropHullConstraint": "section_crop_hull",
    "PlanarPatchHullConstraint": "planar_patch_hull",
    "SupportPatchHullConstraint": "support_patch_hull",
    "SymmetryAnchorHullConstraint": "symmetry_anchor_hull",
    "PrimitiveProxyHullConstraint": "primitive_proxy_hull",
    "CurveAxisHullConstraint": "curve_axis_hull",
    "TouchableConstraint": "touchable",
    "AvoidanceVolumeConstraint": "avoidance",
    "LayoutAvoidanceConstraint": "layout_avoidance",
    "InvertedCarvingAvoidanceConstraint": "inverted_carving_avoidance",
    "FreeSpaceComponentAvoidanceConstraint": "free_space_component_avoidance",
    "HolePreserveAvoidanceConstraint": "hole_preserve_avoidance",
    "CavityKeepoutAvoidanceConstraint": "cavity_keepout_avoidance",
    "SurfaceClearanceAvoidanceConstraint": "surface_clearance_avoidance",
    "BetweenSupportsAvoidanceConstraint": "between_supports_avoidance",
    "SymmetryKeepoutAvoidanceConstraint": "symmetry_keepout_avoidance",
    "CoupledSurfaceClearanceConstraint": "coupled_surface_clearance",
    "ConstraintProgram": "program",
    "PatchExtractor": "hull_extractors",
    "BFSGrowthExtractor": "hull_extractors",
    "NormalSimilarityExtractor": "hull_extractors",
}

VISIBLE_FAMILY_ORDER = ['RandomPatchHullConstraint', 'PartSegmentHullConstraint', 'SectionCropHullConstraint', 'PlanarPatchHullConstraint', 'SupportPatchHullConstraint', 'SymmetryAnchorHullConstraint', 'PrimitiveProxyHullConstraint', 'TouchableConstraint', 'LayoutAvoidanceConstraint', 'InvertedCarvingAvoidanceConstraint', 'SurfaceClearanceAvoidanceConstraint', 'CoupledSurfaceClearanceConstraint']

EXPERIMENTAL_FAMILY_ORDER = ['SmoothPatchHullConstraint', 'CurveAxisHullConstraint', 'FreeSpaceComponentAvoidanceConstraint', 'BetweenSupportsAvoidanceConstraint', 'SymmetryKeepoutAvoidanceConstraint', 'HolePreserveAvoidanceConstraint', 'CavityKeepoutAvoidanceConstraint']



def resolve_constraint_class(name: str):
    if name not in CONSTRAINT_IMPORTS:
        raise ValueError(f"Unknown geometry constraint {name}")
    module_name = CONSTRAINT_IMPORTS[name]
    module = importlib.import_module(f".{module_name}", __package__)
    cls = getattr(module, name)
    return cls


def build_constraint(spec: Dict[str, Any]) -> GeometryConstraint:
    if not isinstance(spec, dict):
        raise ValueError(f"Constraint spec must be dict, got {type(spec).__name__}")
    name = spec.get("name")
    if not isinstance(name, str) or not name:
        raise ValueError(f"Constraint spec missing valid name: {spec}")
    args = spec.get("args", {})
    if not isinstance(args, dict):
        raise ValueError(f"Constraint args must be dict, got {type(args).__name__}")
    cls = resolve_constraint_class(name)
    if not isinstance(cls, type) or not issubclass(cls, GeometryConstraint):
        raise ValueError(f"{name} is not a GeometryConstraint")
    return cls(**args)


def list_registered_constraint_families(*, include_experimental: bool = False) -> List[type]:
    out = []
    names = list(VISIBLE_FAMILY_ORDER)
    if include_experimental:
        names.extend(EXPERIMENTAL_FAMILY_ORDER)
    for name in names:
        cls = resolve_constraint_class(name)
        if isinstance(cls, type):
            out.append(cls)
    return out
