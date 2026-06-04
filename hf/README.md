---
license: other
tags:
- text-to-3d
- 3d-generation
- checkpoint
- geometry-conditioned-generation
pipeline_tag: text-to-3d
---

# Arbor

Arbor is a text-conditioned 3D generation model with geometry constraints. It accepts a prompt plus constraint meshes and generates a 3D mesh through a geometry-conditioned sparse-structure stage followed by TRELLIS SLAT mesh decoding.

Please note: For individuals or organizations generating annual revenue of US $1,000,000 (or local currency equivalent) or more, regardless of the source of that revenue, you must obtain an enterprise commercial license directly from Stability AI before commercially using Arbor, derivative works of Arbor, or outputs from Arbor. See https://stability.ai/license and https://stability.ai/enterprise.

## Model Description

- Developed by: Stability AI
- Model type: Text and geometry constrained 3D generation model
- Repository: https://github.com/Stability-AI/arbor
- Checkpoint: `denoiser_ema0.9999_step0053000.pt`
- Source method: `arbor_mb` from frozen snapshot `93bc0727051338c61b2f6f33f0347c1faa3da349`
- Base stack: TRELLIS text-to-3D and TRELLIS.2 constraint encoding components

## Files

- `arbor_sparse_structure_config.json`: public inference config for Arbor sparse-structure generation.
- `slat_flow_txt_dit_B_64l8p2_geo_router_v1_ft_fp16.json`: generation config retained for method provenance.
- `denoiser_ema0.9999_step0053000.pt`: released Arbor sparse-structure checkpoint.
- Optional parity artifact, if uploaded: `denoiser_step0053000.pt`.

## Quickstart

```bash
git clone https://github.com/Stability-AI/arbor.git
cd arbor

conda create -n arbor python=3.10 -y
conda activate arbor
conda install pytorch==2.4.0 torchvision==0.19.0 pytorch-cuda=11.8 -c pytorch -c nvidia -y
./setup.sh --basic --xformers --spconv

python scripts/download_model_from_hf.py --repo-id StabilityLabs/arbor --output-dir artifacts/model
python examples/run_manual_example.py --example bus_013 --output-root outputs/manual_examples
```

## Intended Uses

Intended uses include research and creative workflows involving constrained 3D asset generation, design exploration, and evaluation of text plus geometry conditioned generation methods.

## Out-of-Scope Uses

Arbor is not intended to generate factual representations of people, events, products, or places. Use must comply with Stability AI's Acceptable Use Policy and license terms.

## Safety

Users should evaluate generated outputs for their own application constraints and apply additional mitigations where needed. Report safety issues to safety@stability.ai and security issues to security@stability.ai.

## Citation

Citation information will be updated with the public Arbor paper record. Until then, cite the Arbor project and upstream TRELLIS work when using this model.
