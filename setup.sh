#!/usr/bin/env bash
# Install Arbor. Tested with Python 3.10, PyTorch 2.4.1, CUDA 12.1, on Linux with an NVIDIA GPU.
#   ./setup.sh --new-env --all      new conda env "arbor" with everything (inference, demo, training)
#   ./setup.sh --all                same, into the active Python environment
set -euo pipefail

NEW_ENV=false; BASIC=false; TRAIN=false; DEMO=false; EXT=false
for arg in "$@"; do
  case "$arg" in
    --new-env) NEW_ENV=true ;;
    --basic) BASIC=true ;;
    --extensions) EXT=true ;;
    --train) TRAIN=true ;;
    --demo) DEMO=true ;;
    --all) BASIC=true; EXT=true; TRAIN=true; DEMO=true ;;
    -h|--help)
      cat <<'EOF'
Usage: ./setup.sh [--new-env] [--basic] [--extensions] [--train] [--demo] [--all]
  --new-env     create and activate a conda env "arbor" (Python 3.10, PyTorch 2.4.1 + CUDA 12.1)
  --basic       Python packages and Arbor itself (editable install)
  --extensions  CUDA extensions: xformers, flash-attn, spconv, kaolin, nvdiffrast, Gaussian rasteriser, o_voxel
                (needs a CUDA 12.1 toolkit with nvcc for the ones built from source)
  --train       extra packages for training (TensorBoard, LPIPS, voxel renderer for snapshots; needs nvcc)
  --demo        Gradio for app.py
  --all         everything above except --new-env
EOF
      exit 0 ;;
    *) echo "Unknown option: $arg (see --help)" >&2; exit 1 ;;
  esac
done

if [[ "$NEW_ENV" == true ]]; then
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda create -n arbor python=3.10 -y
  conda activate arbor
  pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
fi

python - <<'EOF'
import torch
assert torch.cuda.is_available(), "PyTorch does not see a CUDA GPU"
print(f"[setup] torch {torch.__version__}, CUDA {torch.version.cuda}, GPU {torch.cuda.get_device_name(0)}")
EOF

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

if [[ "$BASIC" == true ]]; then
  pip install -r requirements.txt
  pip install "git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8"
  pip install --no-deps -e .
fi

if [[ "$EXT" == true ]]; then
  pip install wheel setuptools packaging psutil ninja   # needed by the --no-build-isolation builds below
  pip install xformers==0.0.28 --index-url https://download.pytorch.org/whl/cu121
  pip install flash-attn==2.8.3 --no-build-isolation
  pip install spconv-cu121==2.3.8
  pip install kaolin==0.18.0 -f https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.4.1_cu121.html
  git clone --depth 1 --branch v0.3.3 https://github.com/NVlabs/nvdiffrast.git "$WORK/nvdiffrast"
  pip install --no-build-isolation "$WORK/nvdiffrast"
  git clone --recurse-submodules https://github.com/autonomousvision/mip-splatting.git "$WORK/mip-splatting"
  pip install --no-build-isolation "$WORK/mip-splatting/submodules/diff-gaussian-rasterization"
  pip install --no-build-isolation --no-deps ./third_party/o_voxel
fi

if [[ "$TRAIN" == true ]]; then
  pip install tensorboard==2.20.0 lpips==0.1.4
  # voxel renderer for the training snapshot images
  git clone --recurse-submodules https://github.com/JeffreyXiang/diffoctreerast.git "$WORK/diffoctreerast"
  pip install --no-build-isolation "$WORK/diffoctreerast"
fi

if [[ "$DEMO" == true ]]; then
  pip install "gradio>=4.44,<6"
fi

echo "[setup] done"
