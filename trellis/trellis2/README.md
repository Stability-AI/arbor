# TRELLIS.2 VAE (Minimal Vendored Subset)

This directory contains only the TRELLIS.2 components needed to encode (and, for
visualization, decode) hull constraint meshes in Arbor:

- `models/sc_vaes/fdg_vae.py`: `FlexiDualGridVaeEncoder` / `FlexiDualGridVaeDecoder`
- `models/sc_vaes/sparse_unet_vae.py`: `SparseUnetVaeEncoder` / `SparseUnetVaeDecoder`
- the sparse tensor / convolution modules they require

The shape and texture VAEs are loaded from `microsoft/TRELLIS.2-4B` by the class name in their config, through the registry in
`models/__init__.py`, and used frozen (no gradients) by `trellis/utils/trellis2_local.py`.

Not included: TRELLIS.2 pipelines, trainers, renderers and the image-to-3D generation stack.
