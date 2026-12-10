#!/bin/bash
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=default
#SBATCH --job-name=metrictrail-hiking
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/fs/nexus-scratch/mchoulas/human-offroad-navigation/logs/metrictrail-hiking-%j.log

# Run MetricTrail (poses + metric depth + fused PLY) on both 1-min 1080p 10fps clips.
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

for clip_base in atoSBS5R6Ag_0120_0180_1080p10 atoSBS5R6Ag_0900_0960_1080p10; do
    clip="$PROJECT/data/${clip_base}.mp4"
    out_dir="$PROJECT/vipe_results/${clip_base}"
    echo "=========================================="
    echo "Running MetricTrail on ${clip_base}..."
    echo "=========================================="
    START=$(date +%s)
    uv run python run.py \
        pipeline=metrictrail \
        streams.base_path="$clip" \
        pipeline.output.path="$out_dir"
    END=$(date +%s)
    echo "MetricTrail tracking finished in $((END - START))s"

    echo "Exporting fused point cloud for ${clip_base}..."
    uv run python -m vipe.metrictrail.pointcloud "$out_dir" \
        --name "$clip_base" \
        --video "$clip" \
        --filter strict
    ls -lh "$out_dir/pose/" "$out_dir/pointcloud/"
done

echo "=== All MetricTrail runs complete ==="
