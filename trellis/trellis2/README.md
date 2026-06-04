# Trellis2 Encoder (Minimal Vendored Subset)

This directory intentionally contains only the Trellis2 components needed for
local geometry-constraint encoding in Arbor:

- `models/sc_vaes/FlexiDualGridVaeEncoder`
- sparse tensor/convolution modules required by that encoder

What is **not** included: Trellis2 pipelines, trainers, renderers, and
image-to-3D generation stack.

The encoder is used in frozen mode only (no gradients) by
`trellis/utils/trellis2_local.py`.
