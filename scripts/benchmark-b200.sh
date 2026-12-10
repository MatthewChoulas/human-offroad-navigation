#!/bin/bash
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=default
#SBATCH --job-name=metrictrail-b200
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/fs/nexus-scratch/mchoulas/human-offroad-navigation/logs/metrictrail-b200-%j.log

# Benchmark MetricTrail (1-min 1080p 10fps clip) on a gamma NVIDIA B200 (sm_100).
set -euo pipefail

PROJECT=/fs/nexus-scratch/mchoulas/human-offroad-navigation
CLIP_BASE="atoSBS5R6Ag_0120_0180_1080p10"
CLIP="$PROJECT/data/${CLIP_BASE}.mp4"
OUT_DIR="$PROJECT/vipe_results/${CLIP_BASE}_b200_bench"

export CONDA_PKGS_DIRS="$PROJECT/conda-pkgs"
export PIP_CACHE_DIR="$PROJECT/pip-cache"
export UV_CACHE_DIR="$PROJECT/uv-cache"
export XDG_CACHE_HOME="$PROJECT/cache"
export HF_HOME="$PROJECT/hf-cache"
export TORCH_HOME="$PROJECT/torch-cache"
export TMPDIR=/tmp
export PYTHONUNBUFFERED=1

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
export VIPE_METRICTRAIL_DPVO_CHECKPOINT="$PROJECT/vipe/checkpoints/dino_dpvo.pth"
export XFORMERS_DISABLED=1

cd "$PROJECT/vipe"

echo "=== Host & GPU ==="
hostname
nvidia-smi

echo "=== Blackwell sm_100 Smoke Test ==="
uv run python - <<'PY'
import torch
print("PyTorch:", torch.__version__, "CUDA:", torch.version.cuda)
print("Device:", torch.cuda.get_device_name(0), "Capability:", torch.cuda.get_device_capability(0))
x = torch.randn(16, 16, device="cuda")
_ = (x @ x).cpu()
print("CUDA matmul smoke test passed")
PY

echo "=== Ensure ViPE & MetricTrail CUDA Kernels Support sm_100 (and sm_86) ==="
uv sync --reinstall-package vipe
uv run python -m vipe.metrictrail.build

echo "=== Starting MetricTrail B200 Benchmark (600 frames, 1080p @ 10fps) ==="
rm -rf "$OUT_DIR"
START=$(date +%s)
uv run python run.py \
    pipeline=metrictrail \
    streams.base_path="$CLIP" \
    pipeline.output.path="$OUT_DIR"
TRACK_END=$(date +%s)
TRACK_SEC=$((TRACK_END - START))
echo "Tracking wall time: ${TRACK_SEC}s"

echo "=== Exporting Fused Point Cloud ==="
uv run python -m vipe.metrictrail.pointcloud "$OUT_DIR" \
    --name "$CLIP_BASE" \
    --video "$CLIP" \
    --filter strict
PLY_END=$(date +%s)
TOTAL_SEC=$((PLY_END - START))
echo "Point cloud export time: $((PLY_END - TRACK_END))s"
echo "Total wall time: ${TOTAL_SEC}s"

uv run python - <<PY
import numpy as np
from pathlib import Path
pose_path = Path("${OUT_DIR}/pose/${CLIP_BASE}.npz")
d = np.load(pose_path)
n = len(d["inds"]) if "inds" in d else len(d[list(d.keys())[0]])
track_sec = max(${TRACK_SEC}, 1)
total_sec = max(${TOTAL_SEC}, 1)
print(f"Poses saved: {n} (keys={list(d.keys())})")
print(f"Tracking throughput: {n / track_sec:.2f} fps ({track_sec}s)")
print(f"End-to-end throughput (incl. PLY): {n / total_sec:.2f} fps ({total_sec}s)")
PY
ls -lh "$OUT_DIR/pose/" "$OUT_DIR/pointcloud/"
