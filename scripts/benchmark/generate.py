#!/usr/bin/env python
"""Generate Arbor outputs for a benchmark split.

Writes <out>/<sample_id>/mesh.ply (plus the pipeline's other outputs) for every object of the split,
with the object's benchmark prompt, constraints and seed. Existing outputs are skipped (resume).

  python scripts/benchmark/generate.py --split manual --out outputs/benchmark/manual
  python scripts/benchmark/generate.py --split auto   --out outputs/benchmark/auto --shard 0/4   # 4 GPUs: shards 0..3
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from arbor.benchmark import data  # noqa: E402


def run_sample(pipe, sample: data.Sample, out_dir: Path):
    """The only place that touches the inference API."""
    from arbor import ConstraintSet, PartLabel

    constraints = ConstraintSet(
        hull=list(sample.hull),
        avoidance=list(sample.avoidance),
        touch=list(sample.touch),
        labels=[PartLabel(mesh=l.mesh, text=l.text) for l in sample.labels],
    )
    return pipe.run(prompt=sample.prompt, constraints=constraints, seed=sample.seed, output_dir=out_dir)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True, help="manual, auto, or a split folder with samples.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="StabilityLabs/arbor", help="Hugging Face repo id or local model folder")
    ap.add_argument("--shard", default="0/1", help="i/N: run every N-th sample starting at i")
    ap.add_argument("--ids", nargs="*", default=[], help="only these sample ids (prefixes allowed)")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    from arbor import ArborPipeline

    i, n = map(int, a.shard.split("/"))
    samples = data.load_samples(a.split)[i::n]
    if a.ids:
        samples = [s for s in samples if any(s.id.startswith(x) for x in a.ids)]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pipe = ArborPipeline(model=a.model)
    failures = []
    for k, s in enumerate(samples):
        d = out / s.id
        if (d / "mesh.ply").is_file() and not a.overwrite:
            continue
        t = time.time()
        try:
            run_sample(pipe, s, d)
            print(f"[{k + 1}/{len(samples)}] {s.id[:8]} {s.category}: {time.time() - t:.0f}s", flush=True)
        except Exception as exc:  # keep going; the scorer counts a missing mesh as an empty object
            failures.append({"id": s.id, "error": repr(exc)})
            print(f"[{k + 1}/{len(samples)}] {s.id[:8]} FAILED: {exc!r}\n{traceback.format_exc()}", flush=True)
    if failures:
        with open(out / f"failures_shard{i}of{n}.jsonl", "w") as f:
            for x in failures:
                f.write(json.dumps(x) + "\n")
        print(f"{len(failures)} samples failed; see {out}/failures_shard{i}of{n}.jsonl", flush=True)


if __name__ == "__main__":
    main()
