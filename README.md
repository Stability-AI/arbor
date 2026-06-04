# Arbor

Arbor is an inference-only release for text-conditioned 3D generation with user-provided geometry constraints. It extends the TRELLIS text-to-3D stack with geometry-conditioned sparse-structure generation, then decodes the generated sparse structure through the TRELLIS SLAT mesh decoder.

Training, dataset construction, benchmark wrappers, launchers, and evaluator-specific plumbing are intentionally excluded from this repository.

## Model

Default model artifacts are hosted at [StabilityLabs/arbor](https://huggingface.co/StabilityLabs/arbor).

The released checkpoint is `denoiser_ema0.9999_step0053000.pt` from the main paper Arbor method. It is not the older baseline Arbor variant.

## Constraints

Arbor accepts three constraint mesh types:

- `hull`: positive geometry that the generated object should occupy or follow. At least one hull mesh is required.
- `avoidance`: geometry that marks regions the generated object should avoid.
- `touch`: geometry that marks regions intended to remain touchable/contact-compatible.

Constraint meshes should be watertight or near-watertight triangle meshes in a shared coordinate frame. The examples use PLY files normalized to TRELLIS-style object coordinates.

## Repository Layout

- `arbor/`: public inference API and CLI.
- `trellis/`: retained TRELLIS/Arbor runtime modules required for inference.
- `third_party/o_voxel/`: vendored O-Voxel extension used for local TRELLIS.2 constraint encoding.
- `configs/`: public inference and generation configs.
- `examples/constraints/`: curated manual demo constraints.
- `examples/run_manual_example.py`: manifest-driven demo runner.
- `scripts/download_model_from_hf.py`: explicit model artifact downloader.

## Installation

Linux with an NVIDIA GPU is required. The reference environment uses Python 3.10, PyTorch 2.4.0, CUDA 11.8, `spconv`, and the vendored `o_voxel` extension.

```bash
git clone git@github.com:Stability-AI/arbor.git
cd arbor

conda create -n arbor python=3.10 -y
conda activate arbor
conda install pytorch==2.4.0 torchvision==0.19.0 pytorch-cuda=11.8 -c pytorch -c nvidia -y

./setup.sh --basic --xformers --spconv
```

If your environment needs a custom OpenSSL runtime, set `LD_LIBRARY_PATH` before running inference.

## Download Model Artifacts

```bash
huggingface-cli login
python scripts/download_model_from_hf.py \
  --repo-id StabilityLabs/arbor \
  --output-dir artifacts/model
```

The inference CLI also downloads missing default artifacts automatically from Hugging Face unless `--no-download` is passed.

## Quickstart

Run a curated manual example:

```bash
python examples/run_manual_example.py \
  --example bus_013 \
  --output-root outputs/manual_examples \
  --seed 1 \
  --steps 50
```

Run directly with custom constraints:

```bash
arbor-infer \
  --prompt "A classic red double-decker bus with rounded edges and black rectangular windows." \
  --hull examples/constraints/bus__bus_013__19cbb410/hull_constraint.ply \
  --avoidance examples/constraints/bus__bus_013__19cbb410/avoidance_constraint.ply \
  --touch examples/constraints/bus__bus_013__19cbb410/touchable_constraint.ply \
  --source-mesh examples/constraints/bus__bus_013__19cbb410/gt_mesh.ply \
  --output-dir outputs/bus_013 \
  --seed 1 \
  --steps 50
```

## Outputs

Each run writes:

- `mesh.ply`: final generated mesh when the sparse structure decodes successfully.
- `ss_surface.npz`: generated sparse-structure occupancy grid for diagnostics.
- `generation_info.json`: prompt, seed, public model file names, sampler settings, token statistics, and signal statistics.

`generation_info.json` stores filenames and public model identifiers rather than internal absolute paths.

## Demo Examples

The release includes four curated examples from the manual constraint set:

- `bus_013`: hull, avoidance, and touch constraints.
- `chair_080`: hull and touch constraints.
- `piano_038`: hull constraint.
- `sink_015`: hull and avoidance constraints.

```bash
python examples/run_manual_example.py --example chair_080 --output-root outputs/manual_examples
python examples/run_manual_example.py --example piano_038 --output-root outputs/manual_examples
python examples/run_manual_example.py --example sink_015 --output-root outputs/manual_examples
```

## Python API

```python
from pathlib import Path
from arbor import ArborPipeline, ConstraintSet

pipeline = ArborPipeline(model_dir="artifacts/model")
result = pipeline.run(
    prompt="A small red toy piano with a rounded rectangular body.",
    constraints=ConstraintSet(
        hull=(Path("examples/constraints/piano__piano_038__8a941e90/hull_constraint.ply"),),
        source_mesh=Path("examples/constraints/piano__piano_038__8a941e90/gt_mesh.ply"),
    ),
    output_dir="outputs/piano_038",
    seed=1,
)
print(result.mesh_path)
```

## License and Attribution

This code and model usage are subject to Stability AI Community License terms. See `LICENSE` and the Hugging Face model card for details. Arbor builds on TRELLIS and TRELLIS.2 components; retained third-party notices are included under `third_party/o_voxel/`.

## Citation

Citation information will be updated with the public Arbor paper record. Until then, cite the Arbor project and the upstream TRELLIS work when using this release.
