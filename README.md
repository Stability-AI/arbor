<div align="center">

# Arbor

**Explicit geometric conditioning for controllable 3D asset generation**

[Project page](https://arbor.jdihlmann.com/) · [Paper](https://arxiv.org/abs/2606.23514) · [Model on Hugging Face](https://huggingface.co/StabilityLabs/arbor) · [Blender add-on](#blender-add-on) · [Citation](#citation)

<img src="docs/assets/teaser.jpg" width="100%" alt="Left: hull (green), avoidance (red) and touch (yellow) constraint meshes. Middle: three chairs generated from different prompts with the same constraints, once with normals and once coloured where they follow the constraint. Right: the chairs placed in a kitchen scene.">

</div>

Arbor generates a 3D object from a text prompt **and** constraint meshes you place in 3D:

| Constraint | Colour | Meaning |
|---|---|---|
| Hull | green | Surfaces the object should cover. At least one is required. |
| Avoidance | red | Volumes the object must stay out of. |
| Touch | yellow | Patches the object should reach, e.g. where feet meet the floor. |

Hull parts can carry a text label ("seat", "handle") that tells the model what that part is. Arbor is built on [TRELLIS](https://github.com/microsoft/TRELLIS) (text-to-3D, XL) and keeps its weights frozen; it adds a geometry router and adapters that read the constraints.

## How it works

<img src="docs/assets/pipeline.jpg" width="100%" alt="Arbor pipeline: constraint meshes are voxelised and encoded by the frozen TRELLIS.2 shape and material encoders, routed to the frozen TRELLIS structure model through trainable adapters, and decoded by a TRELLIS mesh decoder with a trainable hull adapter.">

1. The constraint meshes are voxelised at 512³ and encoded by the frozen TRELLIS.2 shape and material encoders into 32³ geometry tokens (0–2 in the figure).
2. A geometric router gives each 4³ block of the 16³ structure grid its nearby tokens plus a global summary (3).
3. Zero-initialised adapters add this to every block of the frozen TRELLIS-text-xlarge structure model (4).
4. The frozen TRELLIS SLAT model fills in detail. A mesh decoder with a trainable hull adapter reads the same tokens so the final surface follows the hull at 256³ (5).

## Installation

Linux with an NVIDIA GPU with at least 16 GB (inference peaks at about 14 GB). The reference setup is Python 3.10, PyTorch 2.4.1 and CUDA 12.1.

```bash
git clone https://github.com/Stability-AI/arbor.git
cd arbor
./setup.sh --new-env --all
```

`./setup.sh --help` lists the parts (inference only, CUDA extensions, training, demo). The model weights download from Hugging Face on first use.

## Generate

```bash
CHAIR=benchmark/manual/1992d0e786c639b62701b30f258f00e9f6a26a1fc18f4f9b9400d5974a2f3186
arbor-generate \
  --prompt "A traditional dark brown wooden rocking chair with curved rockers and five spindles in the backrest." \
  --hull $CHAIR/hull_000.ply --touch $CHAIR/touch_000.ply --label "chair top=$CHAIR/label_00.ply" \
  --output-dir outputs/chair --seed 0
```

This writes `mesh.ply` (geometry), `mesh.glb` (textured, y-up) and `generation_info.json`.
Constraint meshes are z-up and must lie inside the cube [-0.5, 0.5]³, the frame TRELLIS uses.

From Python:

```python
from arbor import ArborPipeline, ConstraintSet, PartLabel

pipe = ArborPipeline("StabilityLabs/arbor")
result = pipe.run(
    prompt="A wooden chair with a round seat",
    constraints=ConstraintSet(
        hull=["seat.ply", "backrest.ply"],
        touch=["floor_contacts.ply"],
        labels=[PartLabel("seat.ply", "seat")],   # optional, up to 3
    ),
    output_dir="outputs/chair",
    seed=0,
)
print(result.glb_path)
```

### Demo

```bash
python app.py        # http://127.0.0.1:7860
```

### Blender add-on

Draw constraints in Blender and get the results back into the scene.

1. On the GPU machine: `arbor-bridge-server` (keeps the model loaded, listens on port 8765; use an SSH tunnel for a remote GPU).
2. Build the add-on with `python scripts/package_blender_addon.py` and install `dist/arbor_blender_bridge.zip` in Blender (Edit → Preferences → Add-ons → Install).
3. In the sidebar tab **Arbor**: select meshes and mark them Hull, Avoidance or Touch, optionally give hull parts a label, write a prompt, press **Submit To Arbor**. Finished variants are imported into a new collection.

## Results

<img src="docs/assets/comparison.jpg" width="100%" alt="Comparison on hand-made constraint sets: inputs, Arbor, and baselines.">

Scores on the two benchmark splits (Toys4k objects; 32 hand-made and 128 generated constraint sets). Every term is in [0, 1], higher is better.
"Paper" is the published table; "This release" is a fresh install of this repository with the released weights.

| Split | Run | Control Score | Hull covered | Avoid kept | Prompt match | Volume match |
|---|---|---|---|---|---|---|
| hand-made | Paper | 0.763 | 0.899 | 1.000 | 0.933 | 0.700 |
| hand-made | This release | 0.766 | 0.903 | 1.000 | 0.942 | 0.693 |
| generated | Paper | 0.925 | 0.950 | 0.999 | 0.946 | 0.904 |
| generated | This release | 0.925 | 0.951 | 0.998 | 0.947 | 0.904 |

What each term means, confidence intervals, touch results and the commands to reproduce: [docs/benchmark.md](docs/benchmark.md).

## Training

The two trained parts are the structure-model adapters (60k steps) and the hull decoder adapter (12k steps), each on 8× H200.
Data preparation and training commands: [docs/data.md](docs/data.md), [docs/training.md](docs/training.md).

## Repository layout

| Folder | Contents |
|---|---|
| `arbor/` | Inference pipeline, CLI, Blender bridge server, benchmark metrics |
| `trellis/` | TRELLIS code with the Arbor models, datasets, constraint generators and trainers |
| `configs/` | Inference pipeline and the two training configs |
| `scripts/` | Data preparation, benchmark generation and scoring, add-on packaging |
| `benchmark/` | The two benchmark splits: prompts, seeds and constraint meshes |
| `blender/` | Blender add-on source |
| `third_party/o_voxel` | O-Voxel extension from TRELLIS.2 |

## License

Code and weights: [Stability AI Community License](LICENSE.md). Arbor builds on TRELLIS and TRELLIS.2 (MIT, see `licenses/` and `third_party/o_voxel/`).

## Citation

```bibtex
@article{dihlmann2026arbor,
  title   = {Arbor: Explicit Geometric Conditioning for Controllable 3D Asset Generation},
  author  = {Dihlmann, Jan-Niklas and Engelhardt, Andreas and Donne, Simon and Lensch, Hendrik and Boss, Mark},
  journal = {arXiv preprint arXiv:2606.23514},
  year    = {2026}
}
```
