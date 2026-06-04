import importlib

__attributes = {
    "SparseUnetVaeEncoder": "sc_vaes.sparse_unet_vae",
    "SparseUnetVaeDecoder": "sc_vaes.sparse_unet_vae",
    "FlexiDualGridVaeEncoder": "sc_vaes.fdg_vae",
    "FlexiDualGridVaeDecoder": "sc_vaes.fdg_vae",
}

__all__ = list(__attributes.keys())


def __getattr__(name):
    if name not in globals():
        if name in __attributes:
            module_name = __attributes[name]
            module = importlib.import_module(f".{module_name}", __name__)
            globals()[name] = getattr(module, name)
        else:
            raise AttributeError(f"module {__name__} has no attribute {name}")
    return globals()[name]


def _remap_sparse_conv_state_keys(state_dict, model_state_keys):
    """Bridge key naming between flex_gemm (<name>.weight) and spconv (<name>.conv.weight)."""
    remapped = {}
    model_keys = set(model_state_keys)

    for k, v in state_dict.items():
        if k in model_keys:
            remapped[k] = v
            continue

        candidates = []
        if k.endswith(".weight"):
            candidates.append(k[:-7] + ".conv.weight")
        if k.endswith(".bias"):
            candidates.append(k[:-5] + ".conv.bias")
        if ".conv.weight" in k:
            candidates.append(k.replace(".conv.weight", ".weight"))
        if ".conv.bias" in k:
            candidates.append(k.replace(".conv.bias", ".bias"))

        target = None
        for cand in candidates:
            if cand in model_keys and cand not in remapped:
                target = cand
                break

        remapped[target if target is not None else k] = v

    return remapped


def from_pretrained(path: str, **kwargs):
    """Load a model from <path>.json + <path>.safetensors (local or HF repo path)."""
    import os
    import json
    from safetensors.torch import load_file

    is_local = os.path.exists(f"{path}.json") and os.path.exists(f"{path}.safetensors")

    if is_local:
        config_file = f"{path}.json"
        model_file = f"{path}.safetensors"
    else:
        from huggingface_hub import hf_hub_download

        path_parts = path.split("/")
        if len(path_parts) < 3:
            raise ValueError(
                f"Expected HuggingFace path like <org>/<repo>/<subpath>, got: {path}"
            )
        repo_id = f"{path_parts[0]}/{path_parts[1]}"
        model_name = "/".join(path_parts[2:])
        config_file = hf_hub_download(repo_id, f"{model_name}.json")
        model_file = hf_hub_download(repo_id, f"{model_name}.safetensors")

    with open(config_file, "r", encoding="utf-8") as f:
        config = json.load(f)

    model = __getattr__(config["name"])(**config["args"], **kwargs)
    state = load_file(model_file)
    state = _remap_sparse_conv_state_keys(state, model.state_dict().keys())

    load_result = model.load_state_dict(state, strict=False)
    if load_result.missing_keys or load_result.unexpected_keys:
        miss = ", ".join(load_result.missing_keys[:8])
        unexp = ", ".join(load_result.unexpected_keys[:8])
        raise RuntimeError(
            f"Failed to fully load {path}. "
            f"missing={len(load_result.missing_keys)} [{miss}] "
            f"unexpected={len(load_result.unexpected_keys)} [{unexp}]"
        )

    return model
