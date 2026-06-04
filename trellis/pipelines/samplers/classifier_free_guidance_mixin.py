from typing import *


class ClassifierFreeGuidanceSamplerMixin:
    """Separated multi-condition classifier-free guidance.

    Branch definitions:
    - u: unconditional        (no text, no geometry)
    - t: text-only            (text, no geometry)
    - g: geometry-only        (no text, geometry)
    - f: full                 (text, geometry)

    Guidance composition:
    pred = u + s_t * (t - u) + s_g * (g - u) + s_x * (f - t - g + u)

    where:
    - s_t: text guidance scale
    - s_g: geometry guidance scale
    - s_x: interaction guidance scale
    """

    def _inference_model(
        self,
        model,
        x_t,
        t,
        cond,
        neg_cond,
        cfg_strength,
        cfg_text_strength=None,
        cfg_geo_strength=None,
        cfg_cross_strength=0.0,
        **kwargs,
    ):
        s_text = float(cfg_strength if cfg_text_strength is None else cfg_text_strength)
        s_geo = float(0.0 if cfg_geo_strength is None else cfg_geo_strength)
        s_cross = float(cfg_cross_strength)

        def _clear_geo(branch_kwargs):
            branch_kwargs = dict(branch_kwargs)
            branch_kwargs["geo_tokens"] = None
            if "geo_token_semantics" in branch_kwargs:
                branch_kwargs["geo_token_semantics"] = None
            if "geo_query_field" in branch_kwargs:
                branch_kwargs["geo_query_field"] = None
            if "geo_sparse_memory" in branch_kwargs:
                branch_kwargs["geo_sparse_memory"] = None
            return branch_kwargs

        geo_present = any(kwargs.get(key, None) is not None for key in ("geo_tokens", "geo_query_field", "geo_sparse_memory"))

        # u: no text, no geometry
        uncond_kwargs = _clear_geo(kwargs)
        pred_u = super()._inference_model(model, x_t, t, neg_cond, **uncond_kwargs)

        # t: text, no geometry
        text_kwargs = _clear_geo(kwargs)
        pred_t = super()._inference_model(model, x_t, t, cond, **text_kwargs)

        if not geo_present:
            # Degenerates to text-only CFG if geometry is not provided.
            return pred_u + s_text * (pred_t - pred_u)

        # g: no text, geometry
        geo_kwargs = dict(kwargs)
        pred_g = super()._inference_model(model, x_t, t, neg_cond, **geo_kwargs)

        # f: text, geometry
        full_kwargs = dict(kwargs)
        pred_f = super()._inference_model(model, x_t, t, cond, **full_kwargs)

        pred = pred_u + s_text * (pred_t - pred_u) + s_geo * (pred_g - pred_u)
        if s_cross != 0.0:
            pred = pred + s_cross * (pred_f - pred_t - pred_g + pred_u)
        return pred
