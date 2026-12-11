#!/bin/bash
# One-command Nexus Slurm launcher for a preprocessed hiking video directory.
#
# Submits:
#   Stage A (1x RTX A5000 on gamma/default, non-preemptible, ~13 min):
#       Per-video GeoCalib fisheye check + 2-chunk MetricTrail SharedK lock
#   Stage B (Cluster-wide parallel Slurm array across ALL idle RTX A5000 GPUs
#            via scavenger --requeue, ~4 min/chunk):
#       Locked-K MetricTrail + MapAnything (1.5 cm PLY) + 5 cm BEV + Flip-Avg DINOv3 + qc.json
#
# Usage (on Nexus login node):
#   bash scripts/submit-hiking-batch.sh <VIDEO_CHUNKS_DIR_ON_NEXUS> [MAX_CONCURRENT_A5000=16]
set -euo pipefail

if [ $# -lt 1 ]; then
    echo "Usage: $0 <VIDEO_CHUNKS_DIR_ON_NEXUS> [MAX_CONCURRENT_A5000=16]"
    exit 1
fi

VIDEO_DIR="$1"
MAX_CONC="${2:-16}"
PROJECT="/fs/nexus-scratch/mchoulas/human-offroad-navigation"
MANIFEST="$VIDEO_DIR/manifest.json"

if [ ! -f "$MANIFEST" ]; then
    echo "ERROR: manifest.json not found in $VIDEO_DIR"
    exit 1
fi

NUM_CHUNKS=$(python3 -c "import json; print(json.load(open('$MANIFEST'))['num_chunks'])")
VIDEO_NAME=$(python3 -c "import json; print(json.load(open('$MANIFEST'))['video_name'])")
if [ "$NUM_CHUNKS" -le 0 ]; then
    echo "ERROR: manifest.json has 0 chunks."
    exit 1
fi

LOG_DIR="$VIDEO_DIR/logs"
mkdir -p "$LOG_DIR"
LAST_IDX=$((NUM_CHUNKS - 1))

echo "Launching cluster-wide RTX A5000 pipeline for $VIDEO_NAME ($NUM_CHUNKS chunks, up to $MAX_CONC concurrent A5000s)..."

# Stage A: Per-video GeoCalib + 2-chunk MetricTrail SharedK lock (non-preemptible on gamma)
CAL_JOB=$(sbatch --parsable \
    --account=gamma --partition=gamma --qos=default \
    --job-name="cal-${VIDEO_NAME}" \
    --gres=gpu:rtxa5000:1 --cpus-per-task=4 --mem=32G --time=00:40:00 \
    --output="$LOG_DIR/stageA-calibrate-%j.log" \
    --wrap="set -euo pipefail
export XDG_CACHE_HOME='$PROJECT/cache'
export HF_HOME='$PROJECT/hf-cache'
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TORCH_HOME='$PROJECT/torch-cache'
export TMPDIR=/tmp
export PYTHONUNBUFFERED=1
export CUDA_HOME='$PROJECT/vipe-cu128'
export LD_LIBRARY_PATH='$PROJECT/vipe-cu128/lib:$PROJECT/vipe-cu128/lib64:\${LD_LIBRARY_PATH:-}'
export VIPE_METRICTRAIL_DPVO_CHECKPOINT='$PROJECT/vipe/checkpoints/dino_dpvo.pth'
'$PROJECT/env-mapanything/bin/python' '$PROJECT/scripts/calibrate-video.py' \
    --video-dir '$VIDEO_DIR' \
    --project '$PROJECT'"
)
echo "  Stage A (Calibration on gamma rtxa5000): Job $CAL_JOB"

# Stage B: All chunks on cluster-wide RTX A5000s (scavenger --requeue)
ARR_JOB=$(sbatch --parsable \
    --dependency="afterok:${CAL_JOB}" \
    --account=scavenger --partition=scavenger --qos=scavenger --requeue \
    --job-name="proc-${VIDEO_NAME}" \
    --array="0-${LAST_IDX}%${MAX_CONC}" \
    --gres=gpu:rtxa5000:1 --cpus-per-task=4 --mem=32G --time=00:25:00 \
    --output="$LOG_DIR/stageB-a5000-%A_%a.log" \
    --wrap="set -euo pipefail
export XDG_CACHE_HOME='$PROJECT/cache'
export HF_HOME='$PROJECT/hf-cache'
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TORCH_HOME='$PROJECT/torch-cache'
export TMPDIR=/tmp
export MPLCONFIGDIR=/tmp/mpl_\${SLURM_JOB_ID}_\${SLURM_ARRAY_TASK_ID}
export PYTHONUNBUFFERED=1
export CUDA_HOME='$PROJECT/vipe-cu128'
export LD_LIBRARY_PATH='$PROJECT/vipe-cu128/lib:$PROJECT/vipe-cu128/lib64:\${LD_LIBRARY_PATH:-}'
export VIPE_METRICTRAIL_DPVO_CHECKPOINT='$PROJECT/vipe/checkpoints/dino_dpvo.pth'
'$PROJECT/env-mapanything/bin/python' '$PROJECT/scripts/process-chunk.py' \
    --video-dir '$VIDEO_DIR' \
    --chunk-idx \${SLURM_ARRAY_TASK_ID} \
    --project '$PROJECT' \
    --bev-res 0.05 \
    --voxel-size 0.015 \
    --skip-existing"
)
echo "  Stage B (Chunks 0-${LAST_IDX} on cluster-wide RTX A5000s, %${MAX_CONC}): Job $ARR_JOB (afterok:$CAL_JOB)"
echo "Monitor with: squeue -u \$USER"
