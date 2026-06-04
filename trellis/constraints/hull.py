from .patch_hull_base import RatioSpec
from .random_patch_hull import RandomPatchHullConstraint


class HullConstraint(RandomPatchHullConstraint):
    """Backward-compatible alias for the legacy hull constraint name."""

    pass
