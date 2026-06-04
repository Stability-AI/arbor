from typing import *


class GuidanceIntervalSamplerMixin:
    """Apply separated multi-condition guidance inside a timestep interval."""

    def _inference_model(
        self,
        model,
        x_t,
        t,
        cond,
        neg_cond,
        cfg_strength,
        cfg_interval,
        cfg_text_strength=None,
        cfg_geo_strength=None,
        cfg_cross_strength=0.0,
        **kwargs,
    ):
        if not (cfg_interval[0] <= t <= cfg_interval[1]):
            return super()._inference_model(model, x_t, t, cond, **kwargs)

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
