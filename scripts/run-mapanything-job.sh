#!/bin/bash
#SBATCH --account=gamma
#SBATCH --partition=gamma
#SBATCH --qos=default
#SBATCH --job-name=mapanything-mt
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/fs/nexus-scratch/mchoulas/human-offroad-navigation/logs/mapanything-mt-%j.log

# Install MapAnything into scratch venv and run pose-conditioned reconstruction
# using MetricTrail's metric poses + intrinsics on both 1-min clips.
set -euo pipefail

PROJECT=/fs/nexus-scratch/mchoulas/human-offroad-navigation
export UV_CACHE_DIR="$PROJECT/uv-cache"
export PIP_CACHE_DIR="$PROJECT/pip-cache"
export XDG_CACHE_HOME="$PROJECT/cache"
export HF_HOME="$PROJECT/hf-cache"
export TORCH_HOME="$PROJECT/torch-cache"
export TMPDIR=/tmp
export PYTHONUNBUFFERED=1

UV="$PROJECT/vipe-cu128/bin/uv"
VENV="$PROJECT/env-mapanything"

hostname
nvidia-smi

# 1. Clone MapAnything if not present
if [ ! -d "$PROJECT/map-anything/.git" ]; then
    git clone https://github.com/facebookresearch/map-anything.git "$PROJECT/map-anything"
fi

# 2. Create clean Python 3.12 venv and install PyTorch cu128 + MapAnything (no CUDA compile needed)
if [ ! -x "$VENV/bin/python" ]; then
    "$UV" venv --python 3.12 "$VENV"
fi
if ! "$VENV/bin/python" -c "import mapanything, plyfile, cv2" 2>/dev/null; then
    "$UV" pip install --python "$VENV/bin/python" torch torchvision --index-url https://download.pytorch.org/whl/cu128
    "$UV" pip install --python "$VENV/bin/python" -e "$PROJECT/map-anything"
    "$UV" pip install --python "$VENV/bin/python" plyfile opencv-python
fi

# 3. Run pose-conditioned MapAnything on both 1-min clips using MetricTrail's metric poses & intrinsics
for clip_base in atoSBS5R6Ag_0120_0180_1080p10 atoSBS5R6Ag_0900_0960_1080p10; do
    echo "============================================================"
    echo "Running Pose-Conditioned MapAnything on ${clip_base}"
    echo "============================================================"
    "$VENV/bin/python" "$PROJECT/scripts/run-mapanything-metrictrail.py" \
        --video "$PROJECT/data/${clip_base}.mp4" \
        --pose-npz "$PROJECT/vipe_results/${clip_base}/pose/${clip_base}.npz" \
        --intrinsics-npz "$PROJECT/vipe_results/${clip_base}/intrinsics/${clip_base}.npz" \
        --out-ply "$PROJECT/mapanything_results/${clip_base}/${clip_base}_mapanything.ply" \
        --frame-stride 3 \
        --window-size 24 \
        --window-stride 16 \
        --max-depth 20.0 \
        --conf-percentile 20.0 \
        --voxel-size 0.015
done

echo "=== All Pose-Conditioned MapAnything reconstructions complete ==="
