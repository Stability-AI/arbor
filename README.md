# Arbor

Arbor is an inference-only release for text-conditioned 3D generation with user-provided geometry constraints. It extends the TRELLIS text-to-3D stack with geometry-conditioned sparse-structure generation, then decodes the generated sparse structure through the TRELLIS SLAT mesh decoder.

Training, dataset construction, benchmarking, and launch infrastructure are intentionally excluded from this repository.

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

Authenticate with Hugging Face before downloading private or gated artifacts:

```bash
hf auth login
hf auth whoami
```

For non-interactive shells, pass a token without leaving it in shell history:

```bash
read -s HF_TOKEN
hf auth login --token "$HF_TOKEN"
unset HF_TOKEN
hf auth whoami
```

Then download the Arbor artifacts:

```bash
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
  --steps 50
```

Run generation and public condition evaluation together:

```bash
python examples/run_manual_example.py \
  --example bus_013 \
  --output-root outputs/manual_examples \
  --steps 50 \
  --evaluate
```

Curated manual examples use the seed recorded in `examples/manual_examples.json`; pass `--seed` to override it.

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

Each generation run writes:

- `mesh.ply`: final generated mesh when the sparse structure decodes successfully.
- `ss_surface.npz`: generated sparse-structure occupancy grid for diagnostics.
- `generation_info.json`: prompt, seed, public model file names, sampler settings, token statistics, and signal statistics.

`generation_info.json` records the prompt, generation settings, model identifiers, and exported asset filenames.

## Condition Evaluation and Rendering

The public release includes the same style of condition-following checks used for Arbor inspection, without training code or the benchmark runner. The evaluator voxelizes the generated mesh and constraints in normalized object coordinates, computes hull, avoidance, and touch metrics, and writes labeled software-rendered panels. Static panels render four camera views for each visual column so the object can be inspected from all sides.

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

Pass `--save-gif` to also write an animated orbit render of the prediction, constraints, and condition-obedience view. The default orbit speed is 150 ms per frame; use `--gif-duration-ms` to tune it.

Evaluation writes:

- `metrics.json`: nested condition-following metrics and command metadata.
- `metrics_flat.json`: flattened metric names for scripts or spreadsheets.
- `condition_panel.png`: four-view labeled inspection panel with prediction normals, signal-colored constraints, condition-obedience coloring, and metric summary.
- `condition_orbit.gif`: optional orbit render when `--save-gif` is passed.

Primary metric groups:

- `hull_surface` and `hull_volume`: IoU, recall, precision, F1, and voxel counts against the positive hull constraint.
- `avoidance`: violation rate, violation share, clean rate, and affected voxel counts for avoidance regions.
- `touchable`: touch rate, forbidden-volume violation rate, clean rate, contact score, and component contact counts.
- `source_mesh` and `source_surface`: optional reference/GT comparison metrics when `--source-mesh` is provided.
- `sparse_structure_*`: optional metrics for `ss_surface.npz` when `--sparse-structure` is provided.

## Demo Examples

The release includes four curated examples from the manual constraint set:

- `bus_013`: hull, avoidance, and touch constraints.
- `chair_080`: hull and touch constraints, default seed 5.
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
