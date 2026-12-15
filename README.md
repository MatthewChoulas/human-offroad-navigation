# Human Off-Road Navigation: Egocentric Video → Gravity-Aligned 5 cm BEV Geometry & DINOv3 Semantics

Pipeline for converting large-scale (~200 hr) in-the-wild human egocentric hiking videos into **camera-height-invariant, gravity-aligned Bird's-Eye View (BEV) terrain maps** (elevation, slope, micro-relief, obstacles, ground RGB, and DINOv3 visual semantics) paired with metric future walking trajectories.

The BEV representation bridges the camera-height domain gap between human hiking videos (~1.5–1.7 m camera height) and ground robots (~0.3–0.6 m camera height), allowing a **BEV forward-dynamics world model** trained on real robot data to evaluate and adapt human-demonstrated trajectories to robot-specific geometric and semantic physics.

---

## Pre-Scale-Up Validation Checklist

- [x] **Step 1 — Ground-Truth Metric Scale & 3D Geometry Benchmarks:** Validated on **RELLIS-3D** (`00000`, Ouster OS1-64 LiDAR) and **Oxford Spires** (`blenheim-palace-05`, wide-angle `cam0` + cm-accurate poses).
- [x] **Step 2 — Fisheye Detection, Rectification & Global Gravity (`GeoCalib`):** Verified blind fisheye detection (`k1 = -0.489` vs `±0.014` on rectilinear), automatic unwarping, and world-frame gravity consensus across Oxford Spires, RELLIS-3D, and forest hikes.
- [x] **Step 3 — Drift-Free 3D Reconstruction (`MetricTrail` + Pose-Conditioned `MapAnything`):** Eliminated MASt3R-SLAM's unconstrained `Sim(3)` scale collapse; verified GeoCalib-guided reconstruction on `atoSBS5R6Ag` (`0900_0960` and `0120_0180`).
- [x] **Step 4 — 5 cm Gravity-Aligned BEV Geometry & Flip-Averaged DINOv3 Semantics (DONE):** Built and visually verified `5 cm/cell` global & ego-centric BEV maps (resolving individual stair risers, rocks, roots, and fallen branches) plus viewpoint-invariant flip-averaged DINOv3 (`ViT-S/16`) semantic BEV maps on both `0120_0180` and `0900_0960`.
- [x] **Step 5a — Automated Preprocessor, Per-Video Calibration & Slurm Array Runner (DONE):** Built and tested `scripts/preprocess-hiking-videos.py` (intro/outro trim, hard cut & stationary rest-stop removal, 60 s chunks @ 10 fps w/ 10 s overlap), `scripts/calibrate-video.py` (GeoCalib fisheye auto-rectification + 2-chunk `SharedK` lock), `scripts/process-chunk.py` (locked-`K` MetricTrail + MapAnything `1.5 cm` PLY + `5 cm` BEV + Flip-Avg DINOv3 + `qc.json` gate), and `scripts/submit-hiking-batch.sh`.
- [ ] **Step 5b — 10-Hour Pilot Run:** Run in 4 batches of ~2.5 hours on Nexus (`rtxa5000`, `%4`–`%8` Slurm array) and `rsync` full-res `1.5 cm` `.ply` + `5 cm` BEV + DINOv3 outputs to this laptop (`219 GB` free).

---

## End-to-End Pipeline Architecture

```text
Raw YouTube Hiking Video (1080p → 10 fps)
  │
  ▼  [~3–5 s / clip on 24 keyframes]
[Stage 0: GeoCalib (simple_divisional)]
  ├── Radial distortion k1  ──► If |k1| > 0.05 (GoPro Wide/fisheye): undistort to rectilinear pinhole
  ├── Focal length fx       ──► Sanity check / optional fast init for MetricTrail
  └── Per-frame gravity     ──► Rotated into world frame for global BEV +Z (up) axis
  │
  ▼  [~87 s / min tracking (+ ~360 s one-time SharedK per video)]
[Stage 1: NVIDIA MetricTrail (10 fps)]
  └── Drift-free metric 3D camera poses (OpenCV c2w) + shared camera intrinsics K
  │
  ▼  [~70 s / min @ 3.33 fps (stride 3, 24-view windows)]
[Stage 2: Pose-Conditioned MapAnything]
  └── Dense multi-view 3D terrain point cloud (mask_edges + bottom-20% conf filter, 1.5 cm voxels)
  │
  ▼  [~20 s / min CPU]
[Stage 3: Gravity-Aligned 5 cm BEV Geometry Converter] (scripts/build-bev-map.py)
  ├── Global gravity alignment: g_world = robust_median(R_c2w_i @ g_cam_i)
  ├── Canopy stripping (> 2.2 m above local trail ground) & ground-contact height z_gnd(t)
  └── 5 cm/cell ego-centric BEV patches (12.8 m × 12.8 m = 256 × 256):
      [z_rel, obstacle_height, micro_relief, slope_deg, R, G, B, observed] + 5 s future path
  │
  ▼  [~2 s / min GPU]
[Stage 4: Flip-Averaged DINOv3 (ViT-S/16) BEV Semantics] (scripts/extract-dinov3-bev.py)
  ├── 0.5 * (dino(img) + hflip(dino(hflip(img))))  ──► cancels left/right RoPE positional bias
  ├── Inverse-project onto 5 cm BEV ground cells (~97–98% coverage, weighted by exp(-z/2.5))
  └── Compress 384-D → 16–32 PCA channels (75–86% variance) for world-model training
```

---

## Measured Benchmark Results

### 1. RELLIS-3D `00000` (600 frames @ 10 Hz, 52.34 m, Narrow 38° Telephoto `fx = 2813.6 px`)

| Method | Native `SE(3)` ATE | Scale-Aligned `Sim(3)` ATE | Scale Factor (`s` to GT) | Scale Drift | 3D PC Med Acc (`Sim(3)`) | 3D PC F1@0.5m (`Sim(3)`) |
|---|---|---|---|---|---|---|
| Uncalibrated MASt3R-SLAM | `12.56 m` | `2.03 m` | `4.67×` | `1.69×` | — | `8.6%` |
| Uncalibrated MetricTrail + MapAnything | `9.07 m` | `3.09 m` | `2.21×` | `1.20×` | — | `37.5%` (`54.8%` SE3) |
| **Calibrated MetricTrail + MapAnything** | **`4.71 m`** | **`0.40 m`** | `0.77×` (const.) | **`0.98×` (2.2%)** | **`8.5 cm`** | **`92.2%`** (`77.1%` SE3) |

### 2. Oxford Spires `blenheim-palace-05` (600 frames @ 10 Hz, 72.98 m, Wide-Angle `cam0`, 100% Uncalibrated RGB-Only)

| Input Video | Self-Calibrated `fx` (1440 px) | `SE(3)` ATE | `Sim(3)` ATE | Scale Factor | Scale Drift | 1-sec Rot Error |
|---|---|---|---|---|---|---|
| Raw 118° Equidistant Fisheye | `660.2` vs `698.2` (`5.4%` err) | `8.17 m` | `2.83 m` | `1.644×` | `1.640×` | `2.10°` |
| **Rectified 90° Pinhole** | **`719.75` vs `720.00` (`0.03%` err)** | **`3.11 m`** | **`0.15 m`** | **`1.187×`** | **`0.974×` (2.6%)** | **`0.09°`** |

### 3. GeoCalib Calibration & Gravity Validation (`simple_divisional`, 24 keyframes, ~3–5 s/clip)

| Clip | GeoCalib `k1` | GeoCalib `fx` vs. Ref | World Gravity Dispersion | Notes |
|---|---|---|---|---|
| Oxford Spires raw fisheye | **`-0.489`** | `923.9` (distorted) | `2.04°` | Blindly detected & straightened 118° fisheye in 3.2 s |
| RELLIS-3D `00000` telephoto | `-0.004` | `1803.5` vs `2813.6` | **`0.80°`** | Confirmed rectilinear; sub-degree gravity |
| Hiking `0900_0960` | `+0.0005` | **`804.9` vs `801.4` (0.4%)** | `7.53°` | Passing GeoCalib `fx` skipped 6-min SharedK (`3.9 cm` `Sim(3)` diff vs SharedK) |
| Hiking `0120_0180` | `-0.014` | `723.8` vs `802.1` | **`3.21°`** | Recovered exact hiker camera height (`1.53 m`) & `+8.56 m` climb |

---

## Compute & Storage Estimates (200-Hour Scale-Up)

* **Steady-state GPU runtime (per 1-minute clip on 1× RTX A5000):**
  * GeoCalib (once/clip or video): `~4 s`
  * MetricTrail tracking (10 fps, reusing per-video `K`): `~87 s` (one-time `SharedK` per 45-min video: `~360 s`)
  * Pose-Conditioned MapAnything (3.33 fps, 24-view windows): `~70 s`
  * Flip-averaged DINOv3 (`ViT-S/16`) + 5 cm BEV rasterization: `~3 s`
  * **Total:** **~2.7 min per minute of video on 1× A5000** → **~2.8 days for 200 hours on 8× RTX A5000s**.
* **Storage strategy:**
  * Do **not** store raw 1.5 cm `.ply` clouds (~175 MB/min → ~2.1 TB for 200h) or raw 384-D per-point DINO features.
  * Store compact **5 cm BEV tiles** (geometry + RGB + 16–32-D PCA DINOv3 in `fp16`) + MetricTrail poses + source `.mp4` videos (~150–300 GB total for 200 hours).

---

## Key Scripts & Usage

| Script | Purpose |
|---|---|
| `scripts/preprocess-hiking-videos.py` | CPU video pre-filter & chunker: trims intro/outro, detects hard cuts & stationary rest stops, slices 60 s chunks @ 10 fps (10 s overlap) + `manifest.json` & timeline plot. |
| `scripts/calibrate-video.py` | Stage A (1 GPU/video): GeoCalib fisheye check (`\|k1\| > 0.05` → auto-undistort) + 2-chunk MetricTrail `SharedK` consensus (`< 5%`) → writes locked `video_calibration.json`. |
| `scripts/process-chunk.py` | Stage B (Slurm array worker): optional fisheye rectify → GeoCalib gravity → locked-`K` MetricTrail → MapAnything (`1.5 cm` PLY) → `5 cm` BEV + Flip-Avg DINOv3 (`PCA-32`) + `qc.json`. |
| `scripts/submit-hiking-batch.sh` | One-command Nexus Slurm launcher chaining Stage A (`calibrate-video.py`) → Stage B (`--dependency=afterok`, `--array=0-(N-1)%4`). |
| `scripts/run-geocalib-tests.py` | Runs GeoCalib (`pinhole`, `simple_radial`, `simple_divisional`) on sampled video frames; outputs `k1`, `fx`, undistortion previews, and world-frame gravity consensus. |
| `scripts/run-mapanything-metrictrail.py` | Runs pose-conditioned MapAnything (24-view windows, stride 16, `mask_edges=True`, bottom-20% conf mask) conditioned on MetricTrail poses & intrinsics. |
| `scripts/build-bev-map.py` | Aligns 3D cloud to GeoCalib world gravity, strips canopy (`> 2.2 m`), builds `5 cm` global & ego-centric BEV maps, renders synchronized Ego-BEV video, and exports `float16` tensors. |
| `scripts/extract-dinov3-bev.py` | Extracts flip-averaged Meta DINOv3 (`ViT-S/16`) patch features, inverse-projects onto `5 cm` BEV ground cells, fits shared PCA, and renders Geometry + RGB + DINOv3 comparisons. |
| `scripts/render-side-by-side.py` | Fast C++/Python point-cloud side-by-side video renderer (supports `--focal`, `--max-radius`, `--ply-z-up`). |
| `scripts/evaluate-rellis3d.py` | Full `SE(3)`/`Sim(3)` trajectory & KD-tree 3D point-cloud evaluation against RELLIS-3D Ouster LiDAR. |
| `scripts/evaluate-oxford.py` | Trajectory & BEV evaluation against Oxford Spires cm-accurate ground truth. |

### Example: Generate 5 cm BEV Maps & Video Locally
```bash
MPLCONFIGDIR=/tmp/mpl OPENBLAS_NUM_THREADS=1 .venv-reconstruction/bin/python scripts/build-bev-map.py \
  --ply data/reconstruction/mapanything/0120_0180/atoSBS5R6Ag_0120_0180_1080p10_mapanything.ply \
  --pose-npz data/reconstruction/metrictrail/0120_0180/pose/atoSBS5R6Ag_0120_0180_1080p10.npz \
  --geocalib-npz data/geocalib_results/hiking_0120_0180_geocalib.npz \
  --video data/atoSBS5R6Ag_0120_0180_1080p10.mp4 \
  --out-dir data/bev/hiking_0120_0180_5cm \
  --res 0.05 \
  --sample-frames 210,420,480,540
```

---

## UMD Nexus (`gamma` Partition) Cluster Notes

* **Project scratch directory:** `/fs/nexus-scratch/mchoulas/human-offroad-navigation`
* **Environments:**
  * MetricTrail & DINOv3: `vipe/.venv/bin/python` (invoke directly — do **not** use `uv run`, which prunes `yacs`/`numba`/`xformers`)
  * MapAnything & GeoCalib: `env-mapanything/bin/python` (PyTorch cu128)
* **Slurm constraints (`gamma` / `default` QoS):**
  * Max **`--cpus-per-task=4`** (6+ triggers `QOSMaxCpuPerJobLimit`).
  * Use `--gres=gpu:rtxa5000:1` (`sm_86`, 24 GB VRAM — all compiled kernels work natively).
  * Always redirect caches (`XDG_CACHE_HOME`, `HF_HOME`, `TORCH_HOME`, `UV_CACHE_DIR`, `PIP_CACHE_DIR`) into scratch (`/nfshomes/mchoulas` has minimal quota).
* **Weights:** Authorized Meta DINOv3 checkpoint lives at `$TORCH_HOME/hub/checkpoints/dinov3_vits16_pretrain_lvd1689m-08c60483.pth`; GeoCalib checkpoints (`pinhole.tar`, `distorted.tar`) live in `$TORCH_HOME/hub/geocalib/`.


---

## Recent Pipeline Upgrades (v2)
- **`z_roughness` BEV channel:** Per-cell within-ground IQR (`z_p75 - z_p25`, clipped `[0, 1.0] m`) stored in `bev_5cm_geom_rgb.npz` alongside `z_ground`, `obstacle_height`, and `rgb` for capturing sub-5 cm rocks, roots, and gravel roughness.
- **Floating-point removal:** 3D density outlier filter (`5 cm` cube, `>= 4` raw points) + `--conf-percentile 35 --max-depth 15` strips sky/canopy floaters and shrinks `.ply` size by ~38%.
- **Dynamic-actor segmentation mask:** `DeepLabV3-ResNet50` (COCO `person`, `dog`, `bicycle`, `horse`, dilated `15 px` at `640×360`) masks moving hikers and dogs before MapAnything 3D point unprojection and DINOv3 BEV projection (~2 s/chunk overhead; weights pre-cached in Nexus `$TORCH_HOME`).
- **11-hour pilot completed (`9` diverse videos, `712 / 713` chunks, `587` PASS QC = `82.4%`):** verified auto-fisheye rectification (`uq0VjS6MOic`, `RzfO4ZkHGlQ`), parallel RTX A5000 throughput (~130 chunks/hr across ~30 GPUs), and 50 unified `1600×770` 7-panel showcase renders via `scripts/render-showcase-7panel.py`.

---

## Lab PC Quickstart (Hands-Free 200-Hour Run)

1. **Clone & install local dependencies:**
   ```bash
   git clone https://github.com/MatthewChoulas/human-offroad-navigation.git
   cd human-offroad-navigation
   python3 -m venv .venv-reconstruction
   .venv-reconstruction/bin/pip install -r requirements-local.txt
   ```

2. **Open a persistent Nexus SSH ControlMaster inside `tmux`:**
   ```bash
   tmux new -s hiking
   ssh -M -S /tmp/nexus-mchoulas-3 -o ControlPersist=24h -o ServerAliveInterval=30 -o ServerAliveCountMax=20 -fN mchoulas@nexusgamma00.umiacs.umd.edu
   ```

3. **Launch the hands-free wave daemon over the 101-video list (`data/video_list.csv`, `222:29:59` total):**
   ```bash
   .venv-reconstruction/bin/python scripts/run-batch-daemon.py \
     --csv data/video_list.csv \
     --max-active-nexus 2 \
     --workers 6 \
     2>&1 | tee -a /scratch2/mchoulas/human-offroad-navigation/daemon.log
   ```
   - On `gammawks19`, `data/videos`, `data/chunks`, and `data/reconstructed` are symlinked into `/scratch2/mchoulas/human-offroad-navigation/data/` (6.7 TB local scratch) so `/nfshomes` stays clean.
   - Add `--prune-local-inputs` if disk is tight; omit it on `/scratch2` to keep the 10 fps clips/videos for downstream VLM training.
   - Automatically skips any video already present in `data/reconstructed/<VIDEO_ID>/`, reserves Nexus scratch space for in-flight jobs, batches chunks per Slurm array task (to stay below Nexus's `scavenger` `MaxSubmitPU=500` limit), overlaps local prep, and pulls & cleans completed videos automatically.

---

## Monitoring & Operations (Lab PC & Remote via Nexus)

### On the Lab PC (`gammawks19`)
```bash
# Reattach to tmux (detach without stopping: Ctrl+b then d)
tmux attach -t hiking

# Follow daemon log without attaching
tail -f /scratch2/mchoulas/human-offroad-navigation/daemon.log

# Check/reopen the persistent Nexus SSH ControlMaster socket
ssh -S /tmp/nexus-mchoulas-3 -O check mchoulas@nexusgamma00.umiacs.umd.edu
ssh -M -S /tmp/nexus-mchoulas-3 -o ControlPersist=24h -o ServerAliveInterval=30 -o ServerAliveCountMax=20 -fN mchoulas@nexusgamma00.umiacs.umd.edu

# Check local disk space & QC summary of pulled videos
df -h /scratch2 && du -sh /scratch2/mchoulas/human-offroad-navigation/data/*
.venv-reconstruction/bin/python -c "
import json, pathlib
for d in sorted(pathlib.Path('data/reconstructed').glob('*')):
    qcs = list((d / 'processed').glob('*/qc.json'))
    passed = sum(json.loads(p.read_text()).get('pass', False) for p in qcs)
    print(f'{d.name}: {passed}/{len(qcs)} PASS QC')
"
```
*(If you accidentally press `Ctrl+C` inside `tmux`, just re-run the daemon command above — completed videos, encoded chunks, and active Nexus jobs all resume automatically.)*

### Remotely When SSHed Into Nexus (`nexusgamma00.umiacs.umd.edu`)
```bash
# 1. Active GPU jobs (running vs. pending) + Nexus scratch space
squeue -u mchoulas -o "%.14i %.16j %.8T %.10M %R"
echo "---"
df -h /fs/nexus-scratch/mchoulas

# Quick count of GPUs actively running right now
squeue -u mchoulas -t R -h | wc -l

# 2. Chunk progress & QC pass rate for each video currently on Nexus
python3 -c '
import json
from pathlib import Path
for d in sorted(Path("/fs/nexus-scratch/mchoulas/human-offroad-navigation/chunks").glob("*")):
    if not d.is_dir(): continue
    m = json.loads((d / "manifest.json").read_text()) if (d / "manifest.json").exists() else {}
    total = m.get("num_chunks", 0)
    qcs = list((d / "processed").glob("*/qc.json"))
    passed = sum(json.loads(p.read_text()).get("pass", False) for p in qcs)
    cal = "YES" if (d / "video_calibration.json").exists() else "NO"
    print(f"{d.name}: cal={cal} | {len(qcs)}/{total} done ({passed} PASS QC)")
'

# 3. Peek at the most recent Stage B GPU log
ls -t /fs/nexus-scratch/mchoulas/human-offroad-navigation/chunks/*/logs/stageB-*.log | head -n 1 | xargs tail -n 25

# 4. Jump from Nexus to gammawks19 to check daemon.log & pulled videos on /scratch2
ssh gammawks19.umiacs.umd.edu "tail -n 20 /scratch2/mchoulas/human-offroad-navigation/daemon.log && echo '---' && ls -1 /scratch2/mchoulas/human-offroad-navigation/data/reconstructed/"
```
