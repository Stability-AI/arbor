from . import samplers
from .trellis_text_to_3d import TrellisTextTo3DPipeline


def from_pretrained(path: str):
    import json
    import os
    if os.path.exists(f"{path}/pipeline.json"):
        config_file = f"{path}/pipeline.json"
    else:
        from huggingface_hub import hf_hub_download
        config_file = hf_hub_download(path, "pipeline.json")
    with open(config_file, "r", encoding="utf-8") as handle:
        config = json.load(handle)
    if config["name"] != "TrellisTextTo3DPipeline":
        raise ValueError(f"Arbor release supports text pipeline loading only, got {config['name']}")
    return TrellisTextTo3DPipeline.from_pretrained(path)
