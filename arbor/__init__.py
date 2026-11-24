"""Arbor: text + geometry constrained 3D generation."""

__all__ = ["ArborPipeline", "ArborResult", "ConstraintSet", "PartLabel"]


def __getattr__(name):
    if name in __all__:
        from . import pipeline

        return getattr(pipeline, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
