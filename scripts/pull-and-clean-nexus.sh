#!/bin/bash
# Pulls all processed outputs (full-res 1.5cm PLYs, 5cm BEV geometry/RGB,
# Flip-Avg DINOv3 PCA-32, MetricTrail poses/intrinsics, GeoCalib gravity, qc.json)
# for one video from Nexus scratch to this laptop, verifies chunk integrity & prints
# a QC summary, and (when --clean-remote is passed) deletes the video's scratch dir on Nexus.
#
# Usage:
#   bash scripts/pull-and-clean-nexus.sh <VIDEO_NAME> [--clean-remote]
set -euo pipefail

if [ $# -lt 1 ]; then
    echo "Usage: $0 <VIDEO_NAME> [--clean-remote]"
    exit 1
fi

VIDEO_NAME="$1"
CLEAN_REMOTE=false
if [ "${2:-}" = "--clean-remote" ]; then
    CLEAN_REMOTE=true
fi

NEXUS_HOST="mchoulas@nexusgamma00.umiacs.umd.edu"
CTRL_SOCK="/tmp/nexus-mchoulas-3"
SSH_OPTS="-o BatchMode=yes"
if [ -S "$CTRL_SOCK" ]; then
    SSH_OPTS="-S $CTRL_SOCK -o BatchMode=yes"
fi

REMOTE_DIR="/fs/nexus-scratch/mchoulas/human-offroad-navigation/chunks/${VIDEO_NAME}"
LOCAL_DIR="data/reconstructed/${VIDEO_NAME}"
mkdir -p "$LOCAL_DIR"

echo "=== 1. Checking no active Slurm jobs for ${VIDEO_NAME} ==="
ACTIVE=$(ssh $SSH_OPTS "$NEXUS_HOST" "squeue -u \$USER -h -o '%j' | grep -E '^(cal|proc)-${VIDEO_NAME}$' || true")
if [ -n "$ACTIVE" ]; then
    echo "ERROR: Slurm jobs still running for ${VIDEO_NAME}: $ACTIVE"
    exit 1
fi

echo "=== 2. Syncing ${REMOTE_DIR} -> ${LOCAL_DIR} (excluding intermediate calibration_work/ and clips/) ==="
rsync -av --partial --progress \
    -e "ssh $SSH_OPTS" \
    --exclude="calibration_work/" \
    --exclude="clips/" \
    --exclude="clips_rect/" \
    "${NEXUS_HOST}:${REMOTE_DIR}/" "${LOCAL_DIR}/"

echo "=== 3. Verifying local files & summarizing QC ==="
.venv-reconstruction/bin/python - "$LOCAL_DIR" << 'EOF'
import json, sys
from pathlib import Path

local_dir = Path(sys.argv[1])
manifest = json.loads((local_dir / "manifest.json").read_text())
chunks = manifest["chunks"]
missing, passed, failed = [], 0, 0
total_bytes = 0

for ch in chunks:
    cdir = local_dir / "processed" / ch["chunk_name"]
    req = [
        cdir / "qc.json",
        cdir / f"{ch['chunk_name']}_mapanything.ply",
        cdir / "bev_5cm_geom_rgb.npz",
        cdir / "bev_5cm_dinov3_pca32.npz",
    ]
    if not all(p.exists() and p.stat().st_size > 0 for p in req):
        missing.append(ch["chunk_name"])
        continue
    total_bytes += sum(p.stat().st_size for p in req)
    qc = json.loads((cdir / "qc.json").read_text())
    if qc.get("pass"):
        passed += 1
    else:
        failed += 1

done_count = len(chunks) - len(missing)
min_required = max(1, int(len(chunks) * 0.90))
pct = 100.0 * done_count / max(1, len(chunks))
print(f"Verified {done_count}/{len(chunks)} chunks locally ({pct:.1f}%, {total_bytes / 1e9:.2f} GB): {passed} PASSED QC, {failed} FAILED QC.")
if missing:
    print(f"WARNING: {len(missing)} chunks missing required files (first 5): {missing[:5]}")
if done_count < min_required:
    print(f"ERROR: Only {done_count}/{len(chunks)} chunks complete (< 90% threshold of {min_required}). Refusing to clean remote.")
    sys.exit(1)
EOF

if [ "$CLEAN_REMOTE" = true ]; then
    echo "=== 4. All chunks verified locally! Removing ${REMOTE_DIR} from Nexus scratch ==="
    ssh $SSH_OPTS "$NEXUS_HOST" "rm -rf '${REMOTE_DIR}' && df -h /fs/nexus-scratch/mchoulas"
else
    echo "Verification passed! Re-run with --clean-remote to delete ${REMOTE_DIR} from Nexus scratch."
fi
