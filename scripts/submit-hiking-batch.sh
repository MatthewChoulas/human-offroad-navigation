#!/bin/bash
# One-command Nexus Slurm launcher for a preprocessed hiking video directory.
#
# Resource limits (calibrated from 700+ completed chunks: 5-7m runtime, 8-13 GB MaxRSS):
#   Stage A (Calibration on gamma Ampere|Ada excluding 16GB rtxa4000): 30m, 24G RAM, 4 CPUs
#   Stage B (2 high-throughput pools — avoids A6000/Ada straggler tails & 16GB rtxa4000 OOMs):
#       - Pool 1 (gamma default, non-preemptible, 15%): Ampere|Ada (excl gammagpu05)
#       - Pool 2 (scavenger --requeue, 85%): rtxa5000 (24 GB, highest supply & lowest demand)
#   Packs 1 chunk/task (<=120 chunks) or 2 chunks/task (>120 chunks) for short 15-30m
#   backfill-friendly walltimes while staying well below scavenger MaxSubmitPU=500.
#
# Usage (on Nexus login node):
#   bash scripts/submit-hiking-batch.sh <VIDEO_CHUNKS_DIR_ON_NEXUS> [MAX_CONCURRENT_PER_POOL=32] [CHUNKS_PER_TASK=auto]
set -euo pipefail

if [ $# -lt 1 ]; then
    echo "Usage: $0 <VIDEO_CHUNKS_DIR_ON_NEXUS> [MAX_CONCURRENT_PER_POOL=32] [CHUNKS_PER_TASK=auto]"
    exit 1
fi

VIDEO_DIR="$1"
MAX_CONC="${2:-32}"
CHUNKS_PER_TASK="${3:-auto}"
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

if [ "$CHUNKS_PER_TASK" = "auto" ]; then
    if [ "$NUM_CHUNKS" -le 120 ]; then
        CHUNKS_PER_TASK=1
    else
        CHUNKS_PER_TASK=2
    fi
fi

NUM_TASKS=$(( (NUM_CHUNKS + CHUNKS_PER_TASK - 1) / CHUNKS_PER_TASK ))
LAST_IDX=$((NUM_CHUNKS - 1))
LAST_TASK=$((NUM_TASKS - 1))
TASK_MINS=$(( 15 * CHUNKS_PER_TASK ))
TASK_TIME=$(printf "%02d:%02d:00" $((TASK_MINS / 60)) $((TASK_MINS % 60)))

LOG_DIR="$VIDEO_DIR/logs"
mkdir -p "$LOG_DIR"

echo "Launching multi-partition / multi-GPU pipeline for $VIDEO_NAME ($NUM_CHUNKS chunks -> $NUM_TASKS array tasks, ${CHUNKS_PER_TASK} chunks/task, wall=${TASK_TIME})..."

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
START_IDX=\$(( SLURM_ARRAY_TASK_ID * ${CHUNKS_PER_TASK} ))
END_IDX=\$(( START_IDX + ${CHUNKS_PER_TASK} - 1 ))
if [ \"\$END_IDX\" -gt ${LAST_IDX} ]; then END_IDX=${LAST_IDX}; fi
FAILED=0
for CIDX in \$(seq \"\$START_IDX\" \"\$END_IDX\"); do
    echo \"=== Task \${SLURM_ARRAY_TASK_ID}: chunk \${CIDX} (\${START_IDX}..\${END_IDX}) ===\"
    if ! '$PROJECT/env-mapanything/bin/python' '$PROJECT/scripts/process-chunk.py' \
        --video-dir '$VIDEO_DIR' \
        --chunk-idx \"\$CIDX\" \
        --project '$PROJECT' \
        --skip-existing; then
        echo \"WARN: chunk \${CIDX} failed; continuing batch\"
        FAILED=\$((FAILED + 1))
    fi
done
echo \"Task \${SLURM_ARRAY_TASK_ID} finished (failed=\${FAILED}).\""

# Split array tasks across 2 pools (15% non-preemptible gamma Ampere|Ada, 85% scavenger rtxa5000)
E1=$(python3 -c "n=$NUM_TASKS; print(max(0, int(n*0.15)-1))")

submit_pool() {
    local label="$1"; shift
    local start="$1"; shift
    local end="$1"; shift
    if [ "$start" -gt "$end" ] || [ "$start" -gt "$LAST_TASK" ]; then
        return
    fi
    if [ "$end" -gt "$LAST_TASK" ]; then
        end="$LAST_TASK"
    fi
    local cstart=$(( start * CHUNKS_PER_TASK ))
    local cend=$(( (end + 1) * CHUNKS_PER_TASK - 1 ))
    if [ "$cend" -gt "$LAST_IDX" ]; then cend="$LAST_IDX"; fi
    local jid
    jid=$(sbatch --parsable $DEP_FLAG "$@" \
        --job-name="proc-${VIDEO_NAME}" \
        --cpus-per-task=4 --mem=20G --time="$TASK_TIME" \
        --output="$LOG_DIR/stageB-${label}-%A_%a.log" \
        --wrap="$STAGEB_WRAP"
    )
    echo "  Stage B [$label] (tasks ${start}-${end}, chunks ${cstart}-${cend}): Job $jid"
}

GAMMA_CONC=$(( MAX_CONC < 8 ? MAX_CONC : 8 ))
submit_pool "gamma" 0 "$E1" \
    --account=gamma --partition=gamma --qos=default \
    --gres=gpu:1 --constraint="Ampere|Ada" --exclude=gammagpu05 \
    --array="0-${E1}%${GAMMA_CONC}"

submit_pool "a5000" $((E1 + 1)) "$LAST_TASK" \
    --account=scavenger --partition=scavenger --qos=scavenger --requeue \
    --gres=gpu:rtxa5000:1 \
    --array="$((E1 + 1))-${LAST_TASK}%${MAX_CONC}"

echo "Monitor with: squeue -u \$USER"
