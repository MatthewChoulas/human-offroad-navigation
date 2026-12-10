#!/bin/bash
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=default
#SBATCH --job-name=metrictrail-vda
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/fs/nexus-scratch/mchoulas/human-offroad-navigation/logs/metrictrail-vda-%j.log

# Run MetricTrail with ViPE temporal depth fusion (VDA / sVDA + dynamic masks)
# reusing the SharedK-calibrated intrinsics, then export strict+dense PLY clouds.
set -euo pipefail

PROJECT=/fs/nexus-scratch/mchoulas/human-offroad-navigation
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
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$CONDA_PREFIX/lib64:${LD_LIBRARY_PATH:-}"
export VIPE_METRICTRAIL_DPVO_CHECKPOINT="$PROJECT/vipe/checkpoints/dino_dpvo.pth"

cd "$PROJECT/vipe"
hostname
nvidia-smi

# Ensure MetricTrail extras are present (use .venv/bin/python directly so uv run doesn't prune them)
uv pip install --python .venv/bin/python yacs numba xformers==0.0.33.post1

# 1. Static clip (02:00-03:00): Video Depth Anything Large (adaptive_unidepth-l_vda)
CLIP1="atoSBS5R6Ag_0120_0180_1080p10"
OUT1="$PROJECT/vipe_results/${CLIP1}_vda"
echo "=== Running MetricTrail + VDA on ${CLIP1} ==="
START=$(date +%s)
.venv/bin/python run.py \
    pipeline=metrictrail \
    streams.base_path="$PROJECT/data/${CLIP1}.mp4" \
    'pipeline.optional.intrinsics={fx:802.1426,fy:802.1425,cx:960.0,cy:540.0}' \
    pipeline.post.depth_align_model=adaptive_unidepth-l_vda \
    pipeline.output.path="$OUT1"
echo "0120_0180 MetricTrail+VDA finished in $(($(date +%s) - START))s"

.venv/bin/python -m vipe.metrictrail.pointcloud "$OUT1" \
    --name "$CLIP1" \
    --video "$PROJECT/data/${CLIP1}.mp4" \
    --output "$OUT1/pointcloud/${CLIP1}_vda_strict_dense.ply" \
    --filter strict \
    --pixel-stride 1 \
    --voxel-size 0.01 \
    --max-depth 20.0 \
    --max-input-points 30000000 \
    --world-frame
ls -lh "$OUT1/pose/" "$OUT1/pointcloud/"

# 2. Dynamic clip (15:00-16:00 with hikers): dynamic masks + sVDA (adaptive_unidepth-l_svda)
CLIP2="atoSBS5R6Ag_0900_0960_1080p10"
OUT2="$PROJECT/vipe_results/${CLIP2}_svda"
echo "=== Running MetricTrail + Dynamic Masks + sVDA on ${CLIP2} ==="
START=$(date +%s)
.venv/bin/python run.py \
    pipeline=metrictrail \
    streams.base_path="$PROJECT/data/${CLIP2}.mp4" \
    'pipeline.optional.intrinsics={fx:801.3651,fy:801.3650,cx:960.0,cy:540.0}' \
    'pipeline.init.instance={}' \
    pipeline.post.depth_align_model=adaptive_unidepth-l_svda \
    pipeline.output.path="$OUT2"
echo "0900_0960 MetricTrail+sVDA finished in $(($(date +%s) - START))s"

.venv/bin/python -m vipe.metrictrail.pointcloud "$OUT2" \
    --name "$CLIP2" \
    --video "$PROJECT/data/${CLIP2}.mp4" \
    --output "$OUT2/pointcloud/${CLIP2}_svda_strict_dense.ply" \
    --filter strict \
    --pixel-stride 1 \
    --voxel-size 0.01 \
    --max-depth 20.0 \
    --max-input-points 30000000 \
    --world-frame
ls -lh "$OUT2/pose/" "$OUT2/pointcloud/"

echo "=== All MetricTrail + VDA runs complete ==="
