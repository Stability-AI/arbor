from typing import *


# Model kwargs that carry geometry conditioning (Arbor sparse-structure stage). The
# unconditional branch of classifier-free guidance drops all of them together with the
# text prompt. Models without geometry inputs (e.g. the TRELLIS SLAT flow) never receive
# these keys, so dropping is a no-op for them.
GEOMETRY_KWARGS = ("geo_tokens", "geo_token_semantics")


def drop_geometry_kwargs(kwargs: dict) -> dict:
    """Return a copy of ``kwargs`` with every geometry input that is present set to ``None``."""
    out = dict(kwargs)
    for key in GEOMETRY_KWARGS:
        if key in out:
            out[key] = None
    return out


class ClassifierFreeGuidanceSamplerMixin:
    """
    Classifier-free guidance with the official TRELLIS formula:

        pred = (1 + s) * pred(cond) - s * pred(uncond)

    The unconditional branch uses ``neg_cond`` (the null prompt) and drops all geometry
    inputs (see ``GEOMETRY_KWARGS``).
    """

    def _inference_model(self, model, x_t, t, cond, neg_cond, cfg_strength, **kwargs):
        pred = super()._inference_model(model, x_t, t, cond, **kwargs)
        neg_pred = super()._inference_model(model, x_t, t, neg_cond, **drop_geometry_kwargs(kwargs))
        return (1 + cfg_strength) * pred - cfg_strength * neg_pred
