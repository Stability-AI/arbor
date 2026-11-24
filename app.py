"""Gradio demo: prompt + constraint meshes in, textured 3D object out.

    python app.py            # then open http://127.0.0.1:7860
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import gradio as gr

from arbor import ArborPipeline, ConstraintSet, PartLabel

ROOT = Path(__file__).resolve().parent
EXAMPLES = ROOT / "examples" / "examples.json"
PIPELINE: ArborPipeline | None = None


def _paths(files) -> list[Path]:
    return [Path(f if isinstance(f, str) else f.name) for f in (files or [])]


def generate(prompt, hull_files, label_texts, label_files, avoid_files, touch_files, seed, texture):
    hulls = _paths(hull_files)
    if not prompt.strip():
        raise gr.Error("Write a prompt.")
    if not hulls:
        raise gr.Error("Add at least one hull mesh.")
    names = [s.strip() for s in (label_texts or "").split(",")]
    regions = _paths(label_files) or hulls  # labels name the label meshes if given, else the hull meshes
    labels = [PartLabel(path, text) for path, text in zip(regions, names) if text]
    constraints = ConstraintSet(hull=hulls, avoidance=_paths(avoid_files), touch=_paths(touch_files), labels=labels)
    out = Path(tempfile.mkdtemp(prefix="arbor_"))
    result = PIPELINE.run(prompt=prompt, constraints=constraints, output_dir=out, seed=int(seed), texture=bool(texture))
    if result.empty:
        raise gr.Error("; ".join(result.warnings) or "Arbor produced no mesh for this input.")
    shown = result.glb_path or result.mesh_path
    files = [str(p) for p in (result.glb_path, result.mesh_path, result.info_path) if p]
    note = "\n".join(f"- {w}" for w in result.warnings) or f"Done in {result.runtime_s:.0f} s."
    return str(shown), files, note


def _examples() -> list[list]:
    """Rows from the manual benchmark split, with their benchmark seeds."""
    if not EXAMPLES.exists():
        return []
    spec = json.loads(EXAMPLES.read_text())
    split = ROOT / spec["split"]
    samples = [json.loads(line) for line in (split / "samples.jsonl").read_text().splitlines() if line.strip()]
    rows = []
    for prefix in spec["samples"]:
        s = next(x for x in samples if x["id"].startswith(prefix))
        rows.append([
            s["prompt"],
            [str(split / p) for p in s["hull"]],
            ", ".join(l["text"] for l in s["labels"]),
            [str(split / l["mesh"]) for l in s["labels"]],
            [str(split / p) for p in s["avoidance"]],
            [str(split / p) for p in s["touch"]],
            s["seed"],
        ])
    return rows


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Arbor") as demo:
        gr.Markdown(
            "## Arbor: text + geometry constrained 3D generation\n"
            "Give a prompt and constraint meshes (z-up, inside the cube [-0.5, 0.5]³). "
            "**Hull**: surfaces the object should cover. **Avoid**: volumes it must stay out of. "
            "**Touch**: patches it should reach."
        )
        with gr.Row():
            with gr.Column(scale=1):
                prompt = gr.Textbox(label="Prompt", lines=3)
                hull = gr.File(label="Hull meshes (at least one)", file_count="multiple", file_types=[".ply", ".obj", ".stl", ".glb"])
                label_texts = gr.Textbox(label="Part labels, comma separated (optional, up to 3)", placeholder="seat, backrest")
                label_files = gr.File(label="Label meshes, one per label (optional; if empty, labels name the hull meshes in order)", file_count="multiple", file_types=[".ply", ".obj", ".stl", ".glb"])
                avoid = gr.File(label="Avoid meshes", file_count="multiple", file_types=[".ply", ".obj", ".stl", ".glb"])
                touch = gr.File(label="Touch meshes", file_count="multiple", file_types=[".ply", ".obj", ".stl", ".glb"])
                with gr.Row():
                    seed = gr.Number(label="Seed", value=0, precision=0)
                    texture = gr.Checkbox(label="Texture", value=True)
                run = gr.Button("Generate", variant="primary")
            with gr.Column(scale=1):
                view = gr.Model3D(label="Result", clear_color=[1, 1, 1, 1])
                files = gr.File(label="Downloads")
                note = gr.Markdown()
        inputs = [prompt, hull, label_texts, label_files, avoid, touch, seed]
        run.click(generate, inputs=inputs + [texture], outputs=[view, files, note])
        rows = _examples()
        if rows:
            gr.Examples(rows, inputs=inputs, label="Examples from the benchmark")
    return demo


def main() -> None:
    global PIPELINE
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="StabilityLabs/arbor")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true")
    args = ap.parse_args()
    PIPELINE = ArborPipeline(args.model).load()
    build_ui().launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
