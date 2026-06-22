# Arbor

Explicit Geometric Conditioning for Controllable 3D Asset Generation

![Arbor teaser](docs/assets/arbor_teaser.jpg)

[Project Page](https://arbor.jdihlmann.com/) | [Paper](https://arbor.jdihlmann.com/downloads/arbor_paper.pdf) | [Hugging Face Model](https://huggingface.co/StabilityLabs/arbor) | [Citation](#citation)

Arbor generates 3D assets from a text prompt and a small set of geometry constraints. It is built on the TRELLIS text-to-3D stack and adds typed 3D control during sparse-structure generation. The generated sparse structure is decoded with the TRELLIS SLAT mesh decoder.

This repository is an inference release. It contains the public pipeline, model loading code, mesh export, condition metrics, rendering utilities, and curated demos. Training code, dataset construction, benchmark launchers, and internal evaluation wrappers are not included.

## Constraints

Arbor uses three mesh signals:

- `hull`: green regions where the generated object should place geometry. At least one hull mesh is required.
- `avoidance`: red regions that should remain empty.
- `touch`: yellow regions that should remain touchable or in contact.

Constraint meshes should be watertight or near-watertight triangle meshes in the same coordinate frame. The examples use PLY files in TRELLIS-style normalized object coordinates.

## Important Coordinate Note

Arbor follows constraints inside the normalized TRELLIS object box. It does not generate in metric world units.

TRELLIS has a strong object prior: it tends to center the asset and make the asset use the available box. Treat constraints as relative shape controls inside the object box. If one constrained region grows, another part can look smaller because the final object is still normalized to the same box. For example, a taller chair back may require lowering or shrinking the seat region, not only raising the back in absolute space.

## Installation

Linux with an NVIDIA GPU is required. The reference environment uses Python 3.10, PyTorch 2.4.0, CUDA 11.8, `spconv`, and the vendored `o_voxel` extension.

```bash
git clone https://github.com/Stability-AI/arbor.git
cd arbor

conda create -n arbor python=3.10 -y
conda activate arbor
conda install pytorch==2.4.0 torchvision==0.19.0 pytorch-cuda=11.8 -c pytorch -c nvidia -y

./setup.sh --basic --xformers --spconv
```

If your system needs a custom OpenSSL runtime, set `LD_LIBRARY_PATH` before running inference.

## Model Download

Model files are hosted at [StabilityLabs/arbor](https://huggingface.co/StabilityLabs/arbor). Authenticate if the repository is private or gated for your account:

```bash
hf auth login
hf auth whoami
```

For non-interactive shells, pass a token without saving it in shell history:

```bash
read -s HF_TOKEN
hf auth login --token "$HF_TOKEN"
unset HF_TOKEN
hf auth whoami
```

Download the Arbor model files:

```bash
python scripts/download_model_from_hf.py \
  --repo-id StabilityLabs/arbor \
  --output-dir artifacts/model
```

The inference CLI also downloads missing default artifacts on first use unless `--no-download` is passed.

## Quick Start

Run a curated example and render the public condition report:

```bash
python examples/run_manual_example.py \
  --example chair_080 \
  --output-root outputs/manual_examples \
  --steps 50 \
  --evaluate
```

Curated examples use the seed stored in `examples/manual_examples.json`. `chair_080` uses seed 5 by default. Pass `--seed` if you want a different sample.

Run Arbor directly with your own constraints:

```bash
arbor-infer \
  --prompt "A classic red double-decker bus with rounded edges and black rectangular windows." \
  --hull examples/constraints/bus__bus_013__19cbb410/hull_constraint.ply \
  --avoidance examples/constraints/bus__bus_013__19cbb410/avoidance_constraint.ply \
  --touch examples/constraints/bus__bus_013__19cbb410/touchable_constraint.ply \
  --output-dir outputs/bus_013 \
  --seed 1 \
  --steps 50
```

Reference meshes are not used for generation. They are only useful when you want extra comparison metrics in the evaluator.

## Outputs

Each generation run writes:

- `mesh.ply`: final generated mesh when decoding succeeds.
- `ss_surface.npz`: generated sparse-structure occupancy grid.
- `generation_info.json`: prompt, seed, model file names, sampler settings, token statistics, and signal statistics.

## Condition Evaluation

The release includes `arbor-evaluate`, a public version of the condition-following checks used for Arbor inspection. It voxelizes the generated mesh and constraints in normalized object coordinates, computes hull, avoidance, and touch metrics, and writes a labeled four-view panel.

```bash
arbor-evaluate \
  --prediction outputs/manual_examples/bus_013/mesh.ply \
  --hull examples/constraints/bus__bus_013__19cbb410/hull_constraint.ply \
  --avoidance examples/constraints/bus__bus_013__19cbb410/avoidance_constraint.ply \
  --touch examples/constraints/bus__bus_013__19cbb410/touchable_constraint.ply \
  --reference-mesh examples/constraints/bus__bus_013__19cbb410/gt_mesh.ply \
  --sparse-structure outputs/manual_examples/bus_013/ss_surface.npz \
  --output-dir outputs/manual_examples/bus_013/evaluation
```

`--reference-mesh` is optional. It adds reference metrics such as Chamfer distance and F-score. It is not required for inference and does not change the generated mesh.

Pass `--save-gif` to also write an orbit GIF. The default speed is 150 ms per frame; use `--gif-duration-ms` to change it.

Evaluation writes:

- `metrics.json`: nested condition metrics and command metadata.
- `metrics_flat.json`: flattened metrics for scripts or spreadsheets.
- `condition_panel.png`: prediction normals, signal-colored constraints, condition-obedience coloring, and metric summary in one row.
- `condition_orbit.gif`: optional orbit render when `--save-gif` is passed.

Primary metric groups:

- `hull_surface` and `hull_volume`: IoU, recall, precision, F1, and voxel counts against the hull.
- `avoidance`: violation rate, violation share, clean rate, and affected voxel counts.
- `touchable`: touch rate, forbidden-volume violation rate, clean rate, contact score, and component contact counts.
- Reference metrics: optional Chamfer and F-score comparisons when `--reference-mesh` is provided.
- `sparse_structure_*`: optional metrics for `ss_surface.npz` when `--sparse-structure` is provided.

## Demo Examples

The release includes four curated examples from the manual constraint set.

![Arbor demo examples](docs/assets/demo_examples.png)

```bash
python examples/run_manual_example.py --example bus_013 --output-root outputs/manual_examples --evaluate
python examples/run_manual_example.py --example chair_080 --output-root outputs/manual_examples --evaluate
python examples/run_manual_example.py --example piano_038 --output-root outputs/manual_examples --evaluate
python examples/run_manual_example.py --example sink_015 --output-root outputs/manual_examples --evaluate
```

Example constraint coverage:

- `bus_013`: hull, avoidance, and touch.
- `chair_080`: hull and touch.
- `piano_038`: hull.
- `sink_015`: hull and avoidance.

## Python API

```python
from pathlib import Path
from arbor import ArborPipeline, ConstraintSet

pipeline = ArborPipeline(model_dir="artifacts/model")
result = pipeline.run(
    prompt="A small red toy piano with a rounded rectangular body.",
    constraints=ConstraintSet(
        hull=(Path("examples/constraints/piano__piano_038__8a941e90/hull_constraint.ply"),),
    ),
    output_dir="outputs/piano_038",
    seed=1,
)
print(result.mesh_path)
```

## Repository Layout

- `arbor/`: public inference API, CLI, metrics, and rendering.
- `trellis/`: retained TRELLIS and Arbor runtime modules needed for inference.
- `third_party/o_voxel/`: vendored O-Voxel extension used for local TRELLIS.2 constraint encoding.
- `configs/`: public inference and generation configs.
- `examples/constraints/`: curated manual demo constraints.
- `examples/run_manual_example.py`: manifest-driven demo runner.
- `scripts/download_model_from_hf.py`: model artifact downloader.

## Model Files

The Hugging Face repository contains the public Arbor sparse-structure checkpoint and configs used by this release:

- `arbor_sparse_structure_config.json`
- `slat_flow_txt_dit_B_64l8p2_geo_router_v1_ft_fp16.json`
- `denoiser_ema0.9999_step0053000.pt`

You normally do not need to pass these filenames by hand. The downloader and CLI use them as defaults.

## License and Attribution

This code and model usage are subject to the Stability AI Community License terms. See `LICENSE` and the Hugging Face model card for details. Arbor builds on TRELLIS and TRELLIS.2 components; retained third-party notices are included under `third_party/o_voxel/`.

## Citation

```bibtex
@misc{dihlmann2026arbor,
  author = {Dihlmann, Jan-Niklas and Engelhardt, Andreas and Donne, Simon and Lensch, Hendrik and Boss, Mark},
  title = {Arbor: Explicit Geometric Conditioning for Controllable 3D Asset Generation},
  booktitle = {Preprint},
  year = {2026}
}
```
