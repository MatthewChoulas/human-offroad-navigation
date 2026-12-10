#!/bin/bash
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=default
#SBATCH --job-name=hiking-b200-setup
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=/fs/nexus-scratch/mchoulas/human-offroad-navigation/logs/b200-setup-%j.log

# Create a separate Blackwell (sm_100) environment for B200 benchmarking.
set -euo pipefail

PROJECT=/fs/nexus-scratch/mchoulas/human-offroad-navigation
export CONDA_PKGS_DIRS="$PROJECT/conda-pkgs"
export PIP_CACHE_DIR="$PROJECT/pip-cache"
export XDG_CACHE_HOME="$PROJECT/cache"
export TMPDIR=/tmp

# 1. Install CUDA 12.8 toolkit if not present
if [ ! -x "$PROJECT/cuda128/bin/nvcc" ]; then
    /nfshomes/mchoulas/miniconda3/bin/conda create -y -p "$PROJECT/cuda128" \
        --override-channels --strict-channel-priority \
        -c nvidia/label/cuda-12.8.0 -c conda-forge \
        'cuda-toolkit=12.8' 'cuda-version=12.8' 'cuda-nvcc=12.8'
fi
"$PROJECT/cuda128/bin/nvcc" --version

# 2. Create env-b200 if not present
if [ ! -x "$PROJECT/env-b200/bin/python" ]; then
    /nfshomes/mchoulas/miniconda3/bin/conda create -y -p "$PROJECT/env-b200" \
        --override-channels -c conda-forge python=3.11 pip
fi

export PATH="$PROJECT/cuda128/bin:$PROJECT/env-b200/bin:$PATH"
export CUDA_HOME="$PROJECT/cuda128"
export CPATH="$PROJECT/cuda128/include:$PROJECT/cuda128/targets/x86_64-linux/include:${CPATH:-}"
export LD_LIBRARY_PATH="$PROJECT/cuda128/lib:$PROJECT/cuda128/lib64:${LD_LIBRARY_PATH:-}"
export CC=/usr/bin/gcc
export CXX=/usr/bin/g++
export TORCH_CUDA_ARCH_LIST="10.0"
export MAX_JOBS=4

# 3. Install PyTorch with CUDA 12.8 support (Blackwell sm_100) if not already installed
if ! python -c 'import torch' 2>/dev/null; then
    python -m pip install --upgrade pip
    python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
    python -m pip install 'numpy==1.26.4' 'setuptools==70.0.0' wheel ninja packaging cython pyyaml \
        opencv-python scipy plyfile imageio-ffmpeg einops huggingface_hub safetensors \
        gradio trimesh matplotlib tqdm roma
fi

# 4. Patch deprecated .type() -> .scalar_type() for PyTorch 2.7+/2.10+ and build extensions for sm_100
cd "$PROJECT/MASt3R-SLAM"
sed -i 's/tokens\.type()/tokens.scalar_type()/g' thirdparty/mast3r/dust3r/croco/models/curope/kernels.cu
sed -i 's/D11\.type()/D11.scalar_type()/g' mast3r_slam/backend/src/matching_kernels.cu

python -c 'import curope' 2>/dev/null || python -m pip install --no-build-isolation --no-deps thirdparty/mast3r/dust3r/croco/models/curope
python -c 'import mast3r' 2>/dev/null || python -m pip install --no-build-isolation --no-deps thirdparty/mast3r
python -c 'import in3d' 2>/dev/null || python -m pip install --no-build-isolation --no-deps thirdparty/in3d

rm -rf "$PROJECT/tmp/lietorch"
git clone --recursive https://github.com/princeton-vl/lietorch.git "$PROJECT/tmp/lietorch"
(grep -rl 'AT_DISPATCH' "$PROJECT/tmp/lietorch/lietorch/src" || true) | xargs -r sed -i '/AT_DISPATCH/s/\.type()/\.scalar_type()/g'
python -m pip install --no-build-isolation --no-deps "$PROJECT/tmp/lietorch"
python -m pip install --no-build-isolation --no-deps -e .

echo "=== B200 environment setup complete ==="
