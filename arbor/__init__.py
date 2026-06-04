"""Public Arbor inference API."""

__all__ = ["ArborPipeline", "ArborResult", "ConstraintSet"]


def __getattr__(name):
    if name in __all__:
        from .inference import ArborPipeline, ArborResult, ConstraintSet
        return {"ArborPipeline": ArborPipeline, "ArborResult": ArborResult, "ConstraintSet": ConstraintSet}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
