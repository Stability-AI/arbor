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
- Base stack: TRELLIS text-to-3D and TRELLIS.2 constraint encoding components

## Files

- `arbor_sparse_structure_config.json`: public inference config for Arbor sparse-structure generation.
- `slat_flow_txt_dit_B_64l8p2_geo_router_v1_ft_fp16.json`: SLAT mesh generation config used by the public inference pipeline.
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

hf auth login
hf auth whoami
python scripts/download_model_from_hf.py --repo-id StabilityLabs/arbor --output-dir artifacts/model
python examples/run_manual_example.py --example bus_013 --output-root outputs/manual_examples --evaluate
```

For non-interactive shells, store a read token with:

```bash
read -s HF_TOKEN
hf auth login --token "$HF_TOKEN"
unset HF_TOKEN
hf auth whoami
```

## Evaluation Outputs

The GitHub release includes a public `arbor-evaluate` command that computes condition-following metrics and renders inspection panels without training code or the benchmark runner.

```bash
arbor-evaluate \
  --prediction outputs/manual_examples/bus_013/mesh.ply \
  --hull examples/constraints/bus__bus_013__19cbb410/hull_constraint.ply \
  --avoidance examples/constraints/bus__bus_013__19cbb410/avoidance_constraint.ply \
  --touch examples/constraints/bus__bus_013__19cbb410/touchable_constraint.ply \
  --source-mesh examples/constraints/bus__bus_013__19cbb410/gt_mesh.ply \
  --sparse-structure outputs/manual_examples/bus_013/ss_surface.npz \
  --output-dir outputs/manual_examples/bus_013/evaluation
```

The evaluator writes `metrics.json`, `metrics_flat.json`, and `condition_panel.png`; pass `--save-gif` to also write `condition_orbit.gif`.

## Intended Uses

Intended uses include research and creative workflows involving constrained 3D asset generation, design exploration, and assessment of text plus geometry conditioned generation methods.

## Out-of-Scope Uses

Arbor is not intended to generate factual representations of people, events, products, or places. Use must comply with Stability AI's Acceptable Use Policy and license terms.

## Safety

Users should evaluate generated outputs for their own application constraints and apply additional mitigations where needed. Report safety issues to safety@stability.ai and security issues to security@stability.ai.

## Citation

Citation information will be updated with the public Arbor paper record. Until then, cite the Arbor project and upstream TRELLIS work when using this model.
