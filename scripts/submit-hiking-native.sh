#!/usr/bin/env bash
# Run from the Nexus project directory after uploading the native-rate clip.
set -euo pipefail
cd /fs/nexus-scratch/mchoulas/human-offroad-navigation
clip=data/atoSBS5R6Ag_0120_0180_1080p_native.mp4
test -s "$clip"
test -s scripts/hiking_dense.py
launcher=scripts/run-native-dense.sh
sed -e 's/atoSBS5R6Ag_0120_0180_1080p10.mp4/atoSBS5R6Ag_0120_0180_1080p_native.mp4/g' \
    -e 's/hiking-1080p10-dense/hiking-native-dense/g' \
    -e 's/hiking-odometry/hiking-native/g' scripts/run-dense.sh > "$launcher"
grep -q 'subsample: 1' "$launcher"
grep -q 'hiking_dense.py' "$launcher"
grep -q -- '--save-as hiking-native-dense' "$launcher"
grep -q '1080p_native.mp4' "$launcher"
cat >> "$launcher" <<'CHECK'
python - <<'PY'
from pathlib import Path
import cv2
import numpy as np
clip = cv2.VideoCapture('../data/atoSBS5R6Ag_0120_0180_1080p_native.mp4')
n = int(clip.get(cv2.CAP_PROP_FRAME_COUNT))
fps = clip.get(cv2.CAP_PROP_FPS)
poses = np.loadtxt(Path('logs/hiking-native-dense/all-frame-poses.txt'))
assert n > 1700 and abs(fps - 30000/1001) < .001
assert poses.shape == (n, 8) and np.allclose(poses[:, 0], np.arange(n)/fps)
valid = np.isfinite(poses[:, 1:]).all(axis=1)
print(f'Valid poses: {valid.sum()}/{n}', flush=True)
assert valid.all(), f'Frames without a tracked pose: {np.flatnonzero(~valid).tolist()}'
PY
CHECK
sbatch "$launcher"
