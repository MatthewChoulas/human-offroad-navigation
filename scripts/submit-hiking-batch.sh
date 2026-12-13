#!/bin/bash
# One-command Nexus Slurm launcher for a preprocessed hiking video directory.
#
# Resource limits (calibrated from 700+ completed chunks: 5-7m runtime, 8-13 GB MaxRSS):
#   Stage A (Calibration on gamma Ampere|Ada excluding 16GB rtxa4000): 30m, 24G RAM, 4 CPUs
#   Stage B (Disjoint pools across gamma + scavenger on all >=24GB Ampere/Ada GPUs):
#       - Pool 1 (gamma default, non-preemptible): Ampere|Ada (rtxa5000/rtxa6000/l40s, excl gammagpu05)
#       - Pool 2 (scavenger --requeue): rtxa5000 (24 GB)
#       - Pool 3 (scavenger --requeue): rtxa6000 (48 GB, excl tron01)
#       - Pool 4 (scavenger --requeue): Ada (l40s/rtx6000ada — no Hopper, vipe lacks sm_90 kernels)
#       Each chunk: 15m, 20G RAM, 4 CPUs.
#
# Usage (on Nexus login node):
#   bash scripts/submit-hiking-batch.sh <VIDEO_CHUNKS_DIR_ON_NEXUS> [MAX_CONCURRENT_PER_POOL=16]
set -euo pipefail

if [ $# -lt 1 ]; then
    echo "Usage: $0 <VIDEO_CHUNKS_DIR_ON_NEXUS> [MAX_CONCURRENT_PER_POOL=16]"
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

echo "Launching multi-partition / multi-GPU pipeline for $VIDEO_NAME ($NUM_CHUNKS chunks)..."

# Stage A: Per-video GeoCalib + 2-chunk MetricTrail SharedK lock (skip if video_calibration.json exists)
DEP_FLAG=""
if [ -f "$VIDEO_DIR/video_calibration.json" ]; then
    echo "  Stage A: video_calibration.json already exists — skipping calibration."
else
    CAL_JOB=$(sbatch --parsable \
        --account=gamma --partition=gamma --qos=default \
        --job-name="cal-${VIDEO_NAME}" \
        --gres=gpu:1 --constraint="Ampere|Ada" --exclude=gammagpu05 \
        --cpus-per-task=4 --mem=24G --time=00:30:00 \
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
    echo "  Stage A (Calibration on gamma Ampere|Ada): Job $CAL_JOB"
    DEP_FLAG="--dependency=afterok:${CAL_JOB}"
fi

STAGEB_WRAP="set -euo pipefail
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
    --skip-existing"

# Split chunks across 4 disjoint pools (15% gamma Ampere|Ada, 40% scavenger A5000, 25% scavenger A6000, 20% scavenger Ada)
read -r E1 E2 E3 <<< "$(python3 -c "n=$NUM_CHUNKS; a=max(0, int(n*0.15)-1); b=max(a, int(n*0.55)-1); c=max(b, int(n*0.80)-1); print(a, b, c)")"

submit_pool() {
    local label="$1"; shift
    local start="$1"; shift
    local end="$1"; shift
    if [ "$start" -gt "$end" ] || [ "$start" -gt "$LAST_IDX" ]; then
        return
    fi
    if [ "$end" -gt "$LAST_IDX" ]; then
        end="$LAST_IDX"
    fi
    local jid
    jid=$(sbatch --parsable $DEP_FLAG "$@" \
        --job-name="proc-${VIDEO_NAME}" \
        --cpus-per-task=4 --mem=20G --time=00:15:00 \
        --output="$LOG_DIR/stageB-${label}-%A_%a.log" \
        --wrap="$STAGEB_WRAP"
    )
    echo "  Stage B [$label] (chunks ${start}-${end}): Job $jid"
}

GAMMA_CONC=$(( MAX_CONC < 6 ? MAX_CONC : 6 ))
submit_pool "gamma" 0 "$E1" \
    --account=gamma --partition=gamma --qos=default \
    --gres=gpu:1 --constraint="Ampere|Ada" --exclude=gammagpu05 \
    --array="0-${E1}%${GAMMA_CONC}"

submit_pool "a5000" $((E1 + 1)) "$E2" \
    --account=scavenger --partition=scavenger --qos=scavenger --requeue \
    --gres=gpu:rtxa5000:1 \
    --array="$((E1 + 1))-${E2}%${MAX_CONC}"

submit_pool "a6000" $((E2 + 1)) "$E3" \
    --account=scavenger --partition=scavenger --qos=scavenger --requeue \
    --gres=gpu:rtxa6000:1 --exclude=tron01 \
    --array="$((E2 + 1))-${E3}%${MAX_CONC}"

submit_pool "ada" $((E3 + 1)) "$LAST_IDX" \
    --account=scavenger --partition=scavenger --qos=scavenger --requeue \
    --gres=gpu:1 --constraint="Ada" \
    --array="$((E3 + 1))-${LAST_IDX}%${MAX_CONC}"

echo "Monitor with: squeue -u \$USER"
