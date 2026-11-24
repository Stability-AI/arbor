"""Arbor benchmark: the two constraint splits of the paper and the main-table metrics.

data.py       load the benchmark samples (prompt, seed, constraint meshes)
metrics.py    geometry terms: hull recall, avoid depth score, volume, touch respected
retrieval.py  prompt-retrieval term (CLIP on four grey normal-shaded renders)
report.py     per-object Control Score, means, bootstrap CI, tables

See docs/benchmark.md.
"""
