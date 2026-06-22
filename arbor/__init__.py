"""Public Arbor inference and evaluation API."""

__all__ = ["ArborPipeline", "ArborResult", "ConstraintSet", "EvaluationResult", "evaluate_prediction"]


def __getattr__(name):
    if name in {"ArborPipeline", "ArborResult", "ConstraintSet"}:
        from .inference import ArborPipeline, ArborResult, ConstraintSet
        return {"ArborPipeline": ArborPipeline, "ArborResult": ArborResult, "ConstraintSet": ConstraintSet}[name]
    if name in {"EvaluationResult", "evaluate_prediction"}:
        from .evaluation import EvaluationResult, evaluate_prediction
        return {"EvaluationResult": EvaluationResult, "evaluate_prediction": evaluate_prediction}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
