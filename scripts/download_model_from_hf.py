from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

DEFAULT_FILES = [
    "arbor_sparse_structure_config.json",
    "slat_flow_txt_dit_B_64l8p2_geo_router_v1_ft_fp16.json",
    "denoiser_ema0.9999_step0053000.pt",
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Download Arbor model artifacts from Hugging Face.")
    parser.add_argument("--repo-id", default="StabilityLabs/arbor")
    parser.add_argument("--output-dir", default="artifacts/model")
    parser.add_argument("--include-raw-checkpoint", action="store_true")
    args = parser.parse_args()
    patterns = list(DEFAULT_FILES)
    if args.include_raw_checkpoint:
        patterns.append("denoiser_step0053000.pt")
    output_dir = Path(args.output_dir).expanduser().resolve()
    snapshot_download(repo_id=args.repo_id, local_dir=str(output_dir), allow_patterns=patterns + ["README.md", "LICENSE*"])
    print(f"downloaded={output_dir}")
    for path in sorted(output_dir.iterdir()):
        if path.is_file():
            print(path.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
