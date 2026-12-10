#!/bin/bash
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=default
#SBATCH --job-name=metrictrail-setup
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=/fs/nexus-scratch/mchoulas/human-offroad-navigation/logs/metrictrail-setup-%j.log

# Install NVIDIA ViPE + MetricTrail into scratch on Nexus (for RTX A5000/A6000 sm_86).
set -euo pipefail

PROJECT=/fs/nexus-scratch/mchoulas/human-offroad-navigation
export CONDA_PKGS_DIRS="$PROJECT/conda-pkgs"
export PIP_CACHE_DIR="$PROJECT/pip-cache"
export UV_CACHE_DIR="$PROJECT/uv-cache"
export XDG_CACHE_HOME="$PROJECT/cache"
export HF_HOME="$PROJECT/hf-cache"
export TORCH_HOME="$PROJECT/torch-cache"
export TMPDIR=/tmp

# 1. Clone nv-tlabs/vipe
if [ ! -d "$PROJECT/vipe/.git" ]; then
    git clone https://github.com/nv-tlabs/vipe.git "$PROJECT/vipe"
fi
cd "$PROJECT/vipe"

# 2. Create conda env with CUDA 12.8 + uv + eigen
if [ ! -x "$PROJECT/vipe-cu128/bin/uv" ]; then
    /nfshomes/mchoulas/miniconda3/bin/conda env create -p "$PROJECT/vipe-cu128" -f envs/cu128.yml
fi

set +u
source /nfshomes/mchoulas/miniconda3/etc/profile.d/conda.sh
conda activate "$PROJECT/vipe-cu128"
set -u

export CUDA_HOME="$CONDA_PREFIX"
export PATH="$CONDA_PREFIX/bin:$PATH"
export CPATH="$CONDA_PREFIX/include:$CONDA_PREFIX/targets/x86_64-linux/include:${CPATH:-}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$CONDA_PREFIX/lib64:${LD_LIBRARY_PATH:-}"
export CC=/usr/bin/gcc
export CXX=/usr/bin/g++
export TORCH_CUDA_ARCH_LIST="8.6;10.0"
export MAX_JOBS=4

echo "=== nvcc & uv versions ==="
nvcc --version
uv --version

# 3. Sync Python env via uv + install MetricTrail extras
uv sync
uv pip install yacs numba xformers==0.0.33.post1

# 4. Build MetricTrail CUDA kernels (cuda_corr, cuda_ba, lietorch_backends)
uv run python -m vipe.metrictrail.build

# 5. Download DINO-DPVO checkpoint from Hugging Face
mkdir -p "$PROJECT/vipe/checkpoints"
if [ ! -s "$PROJECT/vipe/checkpoints/dino_dpvo.pth" ]; then
    curl -fL --retry 3 \
        "https://huggingface.co/nvidia/metrictrail/resolve/main/dino_dpvo.pth" \
        -o "$PROJECT/vipe/checkpoints/dino_dpvo.pth"
fi
ls -lh "$PROJECT/vipe/checkpoints/dino_dpvo.pth"

echo "=== MetricTrail setup complete ==="
