# Project Handoff — Human Off-Road Navigation

*Last updated: 2026-12-10 · Repo: `https://github.com/MatthewChoulas/human-offroad-navigation.git`*

Read this file together with `README.md` to resume seamlessly on a new machine (e.g., lab PC) with full context of all design decisions, benchmarks, Nexus setup, and next steps.

---

## 1. Project Goal & Downstream Architecture

Convert **200+ hours** of egocentric YouTube hiking videos (`data/video_list.csv`, 101 unique videos, `222:29:59` total) into metric, gravity-aligned 3D terrain + semantic BEV maps and trajectories to train:

1. **Robot-Specific BEV Forward-Dynamics World Model:** Uses `5 cm` BEV geometry (`z_ground`, **`z_roughness`** within-cell IQR `z_p75 - z_p25`, `obstacle_height`), Ground RGB, and Flip-Averaged DINOv3 `PCA-32` semantics to predict terrain interaction and **adapt demonstrated human trajectories** to be smoother/safer for a specific target robot (e.g., wheeled/legged robot with different clearance/kinematics than a human).
2. **Hybrid End-to-End Flow-Matching Navigation Policy:** Combines:
   - **Gravity-aligned `5 cm` Ego-BEV** (embodiment-invariant geometry + terrain semantics — transfers cleanly across camera height differences between human chest/head mount and robot camera), AND
   - **Frozen general VLM backbone on the perspective RGB frame** to capture high-level human navigation cues not distinguishable from top-down BEV alone (e.g., trail signs, houses, gates, other hikers ahead).

---

## 2. Final Production Pipeline (v2 — Verified & Synced to Nexus)

1. **Local CPU Pre-filter & Chunker** (`scripts/preprocess-hiking-videos.py` + `scripts/encode-chunks-parallel.py`):
   - Trims `120 s` from start and end (`--trim-start 120 --trim-end 120`) to remove intros/outros.
   - 30 fps verified hard-cut detection + stationary rest-stop removal (`--static-flow-thresh 1.2 --min-static-sec 8.0`).
   - Encodes 60 s chunks @ 10 fps with 10 s overlap (`--crf 22`, ~55–80 MB/chunk).
2. **Stage A — Per-Video Calibration** (`scripts/calibrate-video.py`, 1× `gamma` RTX A5000, ~18 min/video):
   - **GeoCalib** blind fisheye detection (`SimpleDivisional` `k1`); if `is_fisheye`, auto-undistorts chunks on GPU via `ffmpeg`/`cv2.VideoWriter`.
   - **2-chunk MetricTrail SharedK lock** (`video_calibration.json`) so all chunks share one consistent metric focal length `fx`.
3. **Stage B — Per-Chunk Reconstruction & BEV** (`scripts/process-chunk.py`, cluster-wide `scavenger` RTX A5000s, `%16` concurrent, ~5–7 min/chunk):
   - **GeoCalib** per-frame gravity vectors (24 keyframes) → robust median world gravity alignment.
   - **Locked-K MetricTrail** tracking (~87 s/chunk).
   - **Dynamic-Actor Segmentation Mask (`DeepLabV3-ResNet50`)** (`scripts/run-mapanything-metrictrail.py` & `scripts/extract-dinov3-bev.py`): masks COCO `person (15)`, `dog (12)`, `bicycle (2)`, `horse (13)` dilated by `15 px` at `640×360` (~`2.8 s/chunk`) before both MapAnything point unprojection and DINOv3 BEV projection.
   - **Pose-Conditioned MapAnything** (`stride=3`, 24-view windows, `--conf-percentile 35 --max-depth 15`) + **3D density outlier filter** (`5 cm` cube, `>= 4` raw pts, strips ~30–38% sky/canopy floaters) → `1.5 cm` voxelized `.ply`.
   - **`5 cm` Gravity-Aligned BEV (`bev_5cm_geom_rgb.npz`):** `observed`, `z_ground`, `z_roughness` (`clip(z_p75 - z_p25, 0, 1.0)`), `obstacle_height`, `rgb`, `R_align`, `p0`, `cam_g`.
   - **Flip-Averaged DINOv3 (`ViT-S/16`, `bev_5cm_dinov3_pca32.npz`):** `0.5 * (dino(img) + hflip(dino(hflip(img))))` eliminates RoPE left/right bias (`~96–98%` BEV coverage, `85.9%` variance in 32 PCs).
   - **QC gate (`qc.json`):** checks valid poses, `h_cam`, walking speed, point count, BEV area, and gravity dispersion.

### Key Verified Benchmarks
- **Oxford Spires wide-angle benchmark** (rectified 90° pinhole, uncalibrated MetricTrail + MapAnything): `fx = 719.75` vs `720.00` (`0.034%` err), `Sim(3) ATE = 0.15 m` over `73 m`, `2.6%` drift, `0.09°/s` rotation error.
- **Person/Dog Masking test (`VKnTmpZ98xs_c024`, 3 hikers walking ahead on trail):**
  - Trail-corridor (`±0.35 m`) mean obstacle height: `0.228 m` → **`0.094 m`** (`-59%`).
  - Trail-corridor 95th-percentile obstacle height: `1.210 m` → **`0.346 m`** (`-71%`).
  - False obstacle cells (`> 30 cm`) on walked path: `18.51%` → **`5.75%`** (`-69%` removed) in **`2.8 s`** GPU overhead.

---

## 3. Completed 11-Hour Pilot (Already Reconstructed on Laptop)

9 diverse videos (`11h 06m` raw) were reconstructed end-to-end on Nexus and pulled to Matthew's laptop (`data/reconstructed/`). *(Note: the 8 new videos include `z_roughness` and floating-point filtering; `DeepLabV3` person masking was added right after these 9 completed.)*

| Video ID | Duration | Chunks | PASS QC | Notes |
|---|---:|---:|---:|---|
| `atoSBS5R6Ag` | `0:48:03` | `56 / 56` | `47` (`83.9%`) | Early pilot (no `z_roughness`); 20 cleaned 7-panel videos rendered |
| `uq0VjS6MOic` | `0:20:38` | `20 / 20` | `20` (`100%`) | Little Stony Man; **auto-rectified fisheye** |
| `kCWZo9Caa3I` | `0:29:21` | `30 / 30` | `30` (`100%`) | Eagle Spur Trail (Forest & Wetlands) |
| `C_XJUHV4wgo` | `0:38:57` | `42 / 42` | `37` (`88.1%`) | National Arboretum |
| `RzfO4ZkHGlQ` | `0:46:30` | `51 / 51` | `17` (`33.3%`) | Mount Lassen Peak descent; **auto-rectified fisheye** |
| `VKnTmpZ98xs` | `1:24:03` | `91 / 92` | `65` (`71.4%`) | Old Rag Mountain (chunk 82 rejected by MetricTrail) |
| `kOcznHm1jhg` | `1:50:39` | `102 / 102` | `102` (`100%`) | Fort Duffield Red Trail (KY) |
| `TB2Cq9USKGU` | `2:23:16` | `165 / 165` | `157` (`95.2%`) | Mill Castle Trail (Colorado) |
| `Fg_3dm66340` | `2:24:24` | `155 / 155` | `112` (`72.3%`) | Red Trail to White Oak Ridge Loop |
| **Total** | **`11:05:51`** | **`712 / 713`** | **`587` (`82.4%`)** | **50 unified 7-panel showcase videos rendered** |

---

## 4. Nexus Cluster Configuration & Constraints

- **Login host:** `mchoulas@nexusgamma00.umiacs.umd.edu` (UMD Duo 2FA — keep a persistent SSH ControlMaster open at `/tmp/nexus-mchoulas-3`).
- **Project directory on Nexus:** `/fs/nexus-scratch/mchoulas/human-offroad-navigation`
  - Scratch space: **`98 GB` free / `200 GB`** (`~57 GB` of old unused caches/envs — `conda-pkgs`, `uv-cache`, `env-b200`, `env`, `MASt3R-SLAM`, `pip-cache` — can be deleted if you want `~155 GB` free for bigger waves).
  - Home dir (`/nfshomes/mchoulas`): **`27 GB` free / `30 GB`** — keep ALL caches and job outputs on `/fs/nexus-scratch`, never in `~`.
- **GPU preference (strict):** Submit **RTX A5000s only** (A6000s are busy). `scripts/submit-hiking-batch.sh` is already configured for Stage A on `gamma` (`rtxa5000:1`, `--cpus-per-task=4`) and Stage B on cluster-wide `scavenger` (`rtxa5000:1`, `--requeue`, `%16` concurrent).
- **Envs & pre-cached weights on Nexus:**
  - Always invoke `vipe/.venv/bin/python` directly (never `uv run`).
  - `env-mapanything/bin/python` runs GeoCalib, MapAnything, DeepLabV3, BEV, and DINOv3.
  - All weights are pre-cached in `/fs/nexus-scratch/mchoulas/human-offroad-navigation/torch-cache` and `hf-cache` (DINOv3 `ViT-S/16`, GeoCalib `pinhole.tar` + `distorted.tar`, MapAnything + DINOv2-ViT-G/14, `DeepLabV3-ResNet50`).

---

## 5. Scaling to the Full 200-Hour Run on the Lab PC

- **Measured throughput & estimates (~`13,000` chunks for 200 hours):**
  - **Wall time (pipelined):** **`~4–5 days`** (`~100–130 chunks/hr` across ~16–30 concurrent RTX A5000s; local CPU prep ~30h and `rsync` ~29h hide behind GPU time).
  - **Storage needed on Lab PC:** **`~1.75 TB`** if keeping full-res `1.5 cm` `.ply` clouds (`~135 MB/chunk`), or **`~260 GB`** if keeping only `5 cm` BEV + `z_roughness` + DINOv3 `PCA-32` + trajectories (`~20 MB/chunk`).
- **Launch commands on Lab PC** (see also `README.md`):
  ```bash
  git clone https://github.com/MatthewChoulas/human-offroad-navigation.git
  cd human-offroad-navigation
  python3 -m venv .venv-reconstruction
  .venv-reconstruction/bin/pip install -r requirements-local.txt

  tmux new -s hiking
  ssh -M -S /tmp/nexus-mchoulas-3 -o ControlPersist=24h -o ServerAliveInterval=30 -o ServerAliveCountMax=20 -fN mchoulas@nexusgamma00.umiacs.umd.edu

  .venv-reconstruction/bin/python scripts/run-batch-daemon.py \
    --csv data/video_list.csv \
    --max-active-nexus 2 \
    --prune-local-inputs
  ```
- **Next engineering milestones after launching the 200-hour run:**
  1. Build the PyTorch dataset loader for `5 cm` ego-centric BEV crops (`z_ground`, `z_roughness`, `obstacle_height`, `rgb`, `dinov3_pca32`, `observed`) + future 5 s trajectory + paired perspective RGB frame.
  2. Train the BEV forward-dynamics world model / traversability cost model to smooth/adapt human trajectories for the target robot.
  3. Train the hybrid BEV + frozen VLM flow-matching navigation policy.
