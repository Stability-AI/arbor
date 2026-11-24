from typing import *
from .classifier_free_guidance_mixin import drop_geometry_kwargs


class GuidanceIntervalSamplerMixin:
    """
    Classifier-free guidance applied only for timesteps inside ``cfg_interval``, with the
    official TRELLIS formula:

        pred = (1 + s) * pred(cond) - s * pred(uncond)      if cfg_interval[0] <= t <= cfg_interval[1]
        pred = pred(cond)                                   otherwise

    The unconditional branch uses ``neg_cond`` (the null prompt) and drops all geometry
    inputs (see ``GEOMETRY_KWARGS`` in ``classifier_free_guidance_mixin``).
    """

    def _inference_model(self, model, x_t, t, cond, neg_cond, cfg_strength, cfg_interval, **kwargs):
        if cfg_interval[0] <= t <= cfg_interval[1]:
            pred = super()._inference_model(model, x_t, t, cond, **kwargs)
            neg_pred = super()._inference_model(model, x_t, t, neg_cond, **drop_geometry_kwargs(kwargs))
            return (1 + cfg_strength) * pred - cfg_strength * neg_pred
        else:
            return super()._inference_model(model, x_t, t, cond, **kwargs)
