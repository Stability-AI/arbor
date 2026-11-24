---
license: other
license_name: stabilityai-community
license_link: LICENSE.md
pipeline_tag: text-to-3d
library_name: arbor
tags:
- text-to-3d
- 3d-generation
- geometry-conditioned-generation
- trellis
base_model:
- microsoft/TRELLIS-text-xlarge
---

# Arbor

Arbor generates a 3D object from a text prompt **and** constraint meshes placed in 3D.

![Hull (green), avoidance (red) and touch (yellow) constraints, three chairs generated from different prompts with the same constraints, and the chairs placed in a scene.](assets/teaser.jpg)

| Constraint | Meaning |
|---|---|
| Hull | Surfaces the object should cover (at least one) |
| Avoidance | Volumes the object must stay out of |
| Touch | Patches the object should reach |

Hull parts can carry a short text label such as "seat" or "handle".

- Code, installation, demo and Blender add-on: https://github.com/Stability-AI/arbor
- Paper: https://arxiv.org/abs/2606.23514
- Project page: https://arbor.jdihlmann.com/

## Use

```bash
git clone https://github.com/Stability-AI/arbor.git && cd arbor
./setup.sh --new-env --all
arbor-generate --prompt "A wooden rocking chair" --hull hull.ply --touch feet.ply --output-dir out
```

```python
from arbor import ArborPipeline, ConstraintSet, PartLabel

pipe = ArborPipeline("StabilityLabs/arbor")
result = pipe.run(
    prompt="A wooden chair with a round seat",
    constraints=ConstraintSet(hull=["seat.ply"], touch=["feet.ply"], labels=[PartLabel("seat.ply", "seat")]),
    output_dir="out",
    seed=0,
)
```

Output: `mesh.ply` (geometry), `mesh.glb` (textured, y-up). Constraint meshes are z-up inside [-0.5, 0.5]³.
Needs a CUDA GPU with at least 16 GB; inference peaks at about 14 GB and takes 25 to 55 s per object on an H200.

## How it works

![Arbor pipeline](assets/pipeline.jpg)

Arbor keeps TRELLIS-text-xlarge frozen. Constraint meshes are encoded by the frozen TRELLIS.2 shape and material encoders into geometry tokens. A geometric router hands each region of the 16³ structure grid its nearby tokens and a global summary, and zero-initialised adapters add this to every block of the frozen structure model. A TRELLIS mesh decoder with a trained hull adapter reads the same tokens, so the final surface follows the hull at 256³. Texture comes from the stock TRELLIS Gaussian decoder, baked onto that mesh.

## Files

| File | What it is | Size |
|---|---|---|
| `pipeline.json` | Which models to load and the sampler settings used in the paper | 1 KB |
| `ckpts/ss_flow_arbor_xl.safetensors` + `.json` | Structure model: TRELLIS-text-xlarge with the Arbor router and adapters (1.42B parameters, 444M trained) | 3.75 GB |
| `ckpts/slat_dec_mesh_hull.safetensors` + `.json` | Hull decoder: TRELLIS mesh decoder with the hull adapter (95M parameters) | 200 MB |

Downloaded from their own repositories on first use: `microsoft/TRELLIS-text-xlarge` (SLAT model, Gaussian decoder), `microsoft/TRELLIS-image-large` (structure decoder), `microsoft/TRELLIS.2-4B` (constraint encoders), `openai/clip-vit-large-patch14` (text encoder).

## Training

| | Structure model adapters | Hull decoder adapter |
|---|---|---|
| Data | ABO, HSSD, Objaverse-XL (Sketchfab), with generated constraints and part labels | same |
| Steps | 60k, batch 4 per GPU, lr 1e-4 | 12k |
| Hardware | 8× H200 | 8× H200 |

## Results

Benchmark numbers, splits and the commands to reproduce them: [docs/benchmark.md](https://github.com/Stability-AI/arbor/blob/main/docs/benchmark.md).

## Limitations

- The constraint grid is 32³ for tokens and 64³ for the structure, so constraints thinner than about 1/64 of the object can be missed.
- Touch constraints are followed less reliably than hull and avoidance constraints.
- The hull decoder can smooth away thin repeated details, such as ribs on a roof.
- Only up to 3 part labels are used per object.

## License

Stability AI Community License: free for research, non-commercial use, and commercial use by individuals or organisations with less than US $1M in annual revenue. Above that, commercial use needs an Enterprise License from Stability AI (https://stability.ai/license). TRELLIS and TRELLIS.2 components are MIT licensed.

## Citation

```bibtex
@article{dihlmann2026arbor,
  title   = {Arbor: Explicit Geometric Conditioning for Controllable 3D Asset Generation},
  author  = {Dihlmann, Jan-Niklas and Engelhardt, Andreas and Donne, Simon and Lensch, Hendrik and Boss, Mark},
  journal = {arXiv preprint arXiv:2606.23514},
  year    = {2026}
}
```
