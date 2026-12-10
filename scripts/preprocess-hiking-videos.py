"""CPU Video Pre-Filter & Chunker for in-the-wild YouTube hiking videos.

Scans raw videos rapidly at 2 fps (320x180) via ffmpeg to:
  1. Trim configurable intro & outro (default 30s each) + skip leading/trailing dark/title frames.
  2. Detect hard scene cuts (HSV histogram correlation + structural luma diff).
  3. Detect & drop stationary rest stops (sustained low optical flow) and timelapses (extreme flow).
  4. Slice continuous walking segments into 60s chunks @ 10 fps with 10s overlap (50s stride).
  5. Emit chunks_manifest.json + a timeline diagnostic plot (preprocess_timeline.png).

Usage:
  # Dry-run scan + timeline plot only (fast, ~30s per 48-min video):
  python scripts/preprocess-hiking-videos.py --video data/atoSBS5R6Ag.mp4 --out-dir data/chunks/atoSBS5R6Ag --manifest-only

  # Full scan + encode 10 fps chunks:
  python scripts/preprocess-hiking-videos.py --video data/atoSBS5R6Ag.mp4 --out-dir data/chunks/atoSBS5R6Ag
"""
import argparse
import json
import subprocess
import time
from pathlib import Path

import cv2
import imageio_ffmpeg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def probe_video_duration(video_path: Path) -> tuple[float, int, int, float]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    dur = n_frames / max(fps, 1e-6)
    return dur, w, h, fps


def scan_video_2fps(video_path: Path, scan_fps: float = 2.0, scan_w: int = 320, scan_h: int = 180):
    """Stream downscaled frames at 2 fps via ffmpeg and compute cut + motion metrics."""
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg, "-loglevel", "error", "-i", str(video_path),
        "-vf", f"fps={scan_fps},scale={scan_w}:{scan_h}",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-"
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=10**7)
    frame_bytes = scan_w * scan_h * 3

    hist_corrs = []
    luma_mads = []
    flow_p75s = []
    flow_meds = []
    mean_lumas = []

    prev_gray = None
    prev_hist = None
    n = 0
    while True:
        raw = proc.stdout.read(frame_bytes)
        if len(raw) < frame_bytes:
            break
        bgr = np.frombuffer(raw, dtype=np.uint8).reshape(scan_h, scan_w, 3)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [24, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        mean_lumas.append(float(gray.mean()))

        if prev_gray is not None:
            corr = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL))
            mad = float(np.mean(np.abs(gray.astype(np.float32) - prev_gray.astype(np.float32))))
            flow = cv2.calcOpticalFlowFarneback(
                prev_gray, gray, None,
                pyr_scale=0.5, levels=3, winsize=13, iterations=2, poly_n=5, poly_sigma=1.1, flags=0
            )
            mag = np.hypot(flow[..., 0], flow[..., 1])
            hist_corrs.append(corr)
            luma_mads.append(mad)
            flow_meds.append(float(np.median(mag)))
            flow_p75s.append(float(np.percentile(mag, 75)))
        else:
            hist_corrs.append(1.0)
            luma_mads.append(0.0)
            flow_meds.append(0.0)
            flow_p75s.append(0.0)

        prev_gray = gray
        prev_hist = hist
        n += 1

    proc.stdout.close()
    proc.wait()
    times = np.arange(n, dtype=np.float64) / scan_fps
    return {
        "times": times,
        "hist_corr": np.array(hist_corrs, dtype=np.float32),
        "luma_mad": np.array(luma_mads, dtype=np.float32),
        "flow_med": np.array(flow_meds, dtype=np.float32),
        "flow_p75": np.array(flow_p75s, dtype=np.float32),
        "mean_luma": np.array(mean_lumas, dtype=np.float32),
    }


def verify_cuts_at_native_fps(
    video_path: Path,
    candidate_times: np.ndarray,
    native_hist_thresh: float = 0.45,
    native_mad_thresh: float = 30.0,
) -> np.ndarray:
    """Verify 2-fps candidate cuts at native video framerate (~33ms step).
    Passing close to a rock/tree changes a lot over 0.5s, but is smooth over 33ms;
    a true hard cut has a sharp instantaneous jump between two consecutive native frames."""
    if len(candidate_times) == 0:
        return np.zeros(0, dtype=bool)
    cap = cv2.VideoCapture(str(video_path))
    fps = max(float(cap.get(cv2.CAP_PROP_FPS)), 1.0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    confirmed = np.zeros(len(candidate_times), dtype=bool)

    for k, t_s in enumerate(candidate_times):
        # Search a ±0.6s window around the 2-fps candidate at native fps
        f0 = max(0, int(round((t_s - 0.6) * fps)))
        f1 = min(total - 1, int(round((t_s + 0.6) * fps)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        prev_gray = None
        prev_hist = None
        min_corr = 1.0
        max_mad = 0.0
        for _ in range(f0, f1 + 1):
            ok, bgr = cap.read()
            if not ok:
                break
            small = cv2.resize(bgr, (320, 180), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1], None, [24, 16], [0, 180, 0, 256])
            cv2.normalize(hist, hist)
            if prev_gray is not None:
                c = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL))
                m = float(np.mean(np.abs(gray.astype(np.float32) - prev_gray.astype(np.float32))))
                if c < min_corr:
                    min_corr = c
                if m > max_mad:
                    max_mad = m
            prev_gray = gray
            prev_hist = hist
        # Confirm as true hard cut only if two consecutive native frames jump sharply
        if min_corr < native_hist_thresh or (min_corr < 0.60 and max_mad > native_mad_thresh):
            confirmed[k] = True
    cap.release()
    return confirmed


def detect_cuts_and_valid_spans(
    metrics: dict,
    duration: float,
    video_path: Path | None = None,
    scan_fps: float = 2.0,
    trim_start: float = 120.0,
    trim_end: float = 120.0,
    cut_hist_thresh: float = 0.65,
    cut_mad_thresh: float = 48.0,
    static_flow_thresh: float = 1.2,
    min_static_sec: float = 8.0,
    max_flow_thresh: float = 28.0,
    cut_pad_sec: float = 1.5,
):
    times = metrics["times"]
    n = len(times)
    if n == 0:
        return [], np.zeros(0, dtype=bool), np.zeros(0, dtype=bool), np.zeros(0, dtype=bool)

    # 1. Hard scene cuts: 2-fps candidate detection, then native-fps (33ms) verification!
    cand_cut = (metrics["hist_corr"] < cut_hist_thresh) | (
        (metrics["luma_mad"] > cut_mad_thresh) & (metrics["hist_corr"] < 0.72)
    )
    cand_cut[0] = False
    is_cut = np.zeros(n, dtype=bool)
    cand_idxs = np.where(cand_cut)[0]
    if video_path is not None and len(cand_idxs) > 0:
        ok_mask = verify_cuts_at_native_fps(video_path, times[cand_idxs])
        is_cut[cand_idxs[ok_mask]] = True
    else:
        is_cut = cand_cut

    # 2. Dark / fade frames (intros, black transitions, lens-covered moments)
    is_dark = metrics["mean_luma"] < 14.0

    # 3. Stationary rest stops: sustained low optical flow for >= min_static_sec
    low_flow = metrics["flow_p75"] < static_flow_thresh
    min_static_frames = max(1, int(round(min_static_sec * scan_fps)))
    is_static = np.zeros(n, dtype=bool)
    i = 0
    while i < n:
        if low_flow[i]:
            j = i
            while j < n and low_flow[j]:
                j += 1
            if (j - i) >= min_static_frames:
                is_static[i:j] = True
            i = j
        else:
            i += 1

    # 4. Timelapse / chaotic glitch frames
    is_timelapse = metrics["flow_med"] > max_flow_thresh

    # Combine into valid mask
    valid = np.ones(n, dtype=bool)
    valid[times < trim_start] = False
    valid[times > max(0.0, duration - trim_end)] = False
    valid[is_dark | is_static | is_timelapse] = False

    # Pad around every hard cut so chunks never include transition frames
    pad_f = max(1, int(round(cut_pad_sec * scan_fps)))
    for idx in np.where(is_cut)[0]:
        valid[max(0, idx - pad_f) : min(n, idx + pad_f + 1)] = False

    # Extract contiguous valid spans
    spans = []
    i = 0
    while i < n:
        if valid[i]:
            j = i
            while j < n and valid[j]:
                j += 1
            t0 = float(times[i])
            t1 = float(times[min(j - 1, n - 1)])
            if t1 - t0 >= 25.0:
                spans.append((t0, t1))
            i = j
        else:
            i += 1

    return spans, is_cut, is_static, valid


def slice_chunks(spans, metrics, scan_fps=2.0, chunk_sec=60.0, overlap_sec=10.0, min_chunk_sec=45.0):
    stride = chunk_sec - overlap_sec
    assert stride > 0
    chunks = []
    times = metrics["times"]
    for span_idx, (t0, t1) in enumerate(spans):
        dur = t1 - t0
        if dur < min_chunk_sec:
            continue
        if dur <= chunk_sec:
            starts = [t0]
        else:
            starts = []
            cur = t0
            while cur + chunk_sec <= t1 + 1e-6:
                starts.append(cur)
                cur += stride
            # Include tail chunk if remaining uncovered > 25s
            if t1 - (starts[-1] + chunk_sec) > 25.0:
                starts.append(max(t0, t1 - chunk_sec))

        for s in starts:
            e = min(t1, s + chunk_sec)
            if e - s < min_chunk_sec:
                continue
            m = (times >= s) & (times <= e)
            chunks.append({
                "chunk_idx": len(chunks),
                "span_idx": span_idx,
                "start_s": round(float(s), 2),
                "end_s": round(float(e), 2),
                "duration_s": round(float(e - s), 2),
                "median_flow_px": round(float(np.median(metrics["flow_med"][m])), 2) if m.any() else 0.0,
                "p75_flow_px": round(float(np.median(metrics["flow_p75"][m])), 2) if m.any() else 0.0,
            })
    return chunks


def encode_chunk(video_path: Path, out_mp4: Path, start_s: float, duration_s: float, out_fps: float = 10.0):
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg, "-loglevel", "error", "-y",
        "-ss", f"{start_s:.3f}", "-i", str(video_path),
        "-t", f"{duration_s:.3f}",
        "-vf", f"fps={out_fps}",
        "-an", "-c:v", "libx264", "-crf", "18", "-preset", "veryfast",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_mp4),
    ]
    subprocess.run(cmd, check=True)


def save_timeline_plot(out_png: Path, video_name: str, duration: float, metrics: dict, is_cut, is_static, valid, chunks, trim_start, trim_end, static_flow_thresh=1.2):
    times_min = metrics["times"] / 60.0
    fig, axes = plt.subplots(3, 1, figsize=(16, 8.5), dpi=140, sharex=True)

    ax = axes[0]
    ax.plot(times_min, metrics["flow_p75"], lw=1.0, color="#2563eb", label="75th-pct Optical Flow (px @ 2fps)")
    ax.axhline(static_flow_thresh, color="#dc2626", ls="--", lw=1.0, label=f"Stationary threshold ({static_flow_thresh:.1f} px)")
    ax.fill_between(times_min, 0, metrics["flow_p75"].max() * 1.05, where=is_static, color="#f97316", alpha=0.28, label="Dropped: Stationary rest stop")
    ax.axvspan(0, trim_start / 60.0, color="#6b7280", alpha=0.25, label="Trimmed intro/outro")
    ax.axvspan(max(0, duration - trim_end) / 60.0, duration / 60.0, color="#6b7280", alpha=0.25)
    ax.set_ylabel("Optical Flow (px)")
    ax.set_title(f"{video_name} ({duration/60:.1f} min) — Pre-Filter & Chunking Timeline ({len(chunks)} chunks @ 60s, 10s overlap)", fontsize=12.5, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.5, ncol=2); ax.grid(alpha=0.25)

    ax = axes[1]
    ax.plot(times_min, metrics["hist_corr"], lw=1.0, color="#059669", label="HSV Histogram Correlation")
    ax.axhline(0.68, color="#dc2626", ls="--", lw=1.0, label="Hard cut threshold (0.68)")
    cut_t = times_min[is_cut]
    if len(cut_t):
        ax.scatter(cut_t, metrics["hist_corr"][is_cut], color="#dc2626", s=22, zorder=5, label=f"Detected hard cuts ({len(cut_t)})")
    ax.set_ylabel("Hist Corr"); ax.set_ylim(-0.05, 1.05)
    ax.legend(loc="lower right", fontsize=8.5); ax.grid(alpha=0.25)

    ax = axes[2]
    ax.fill_between(times_min, 0, 1, where=valid, color="#bbf7d0", alpha=0.6, label="Valid continuous walking")
    for k, ch in enumerate(chunks):
        y0 = 0.15 if (k % 2 == 0) else 0.55
        ax.barh(y0, (ch["end_s"] - ch["start_s"]) / 60.0, left=ch["start_s"] / 60.0, height=0.28,
                color="#1d4ed8" if (k % 2 == 0) else "#0284c7", edgecolor="white", lw=0.5, alpha=0.85)
    ax.set_ylim(0, 1.0); ax.set_yticks([0.29, 0.69]); ax.set_yticklabels(["Even chunks", "Odd chunks"])
    ax.set_xlabel("Video Time (minutes)")
    kept_min = sum(c["duration_s"] for c in chunks) / 60.0
    ax.set_title(f"Extracted 60s Chunks (10s overlap): {len(chunks)} chunks ({kept_min:.1f} total chunk-min)", fontsize=11)
    ax.grid(alpha=0.25)

    plt.tight_layout()
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--trim-start", type=float, default=120.0, help="Seconds to trim from video start (intro/logos)")
    ap.add_argument("--trim-end", type=float, default=120.0, help="Seconds to trim from video end (outro/logos)")
    ap.add_argument("--chunk-sec", type=float, default=60.0)
    ap.add_argument("--overlap-sec", type=float, default=10.0)
    ap.add_argument("--min-chunk-sec", type=float, default=45.0)
    ap.add_argument("--out-fps", type=float, default=10.0)
    ap.add_argument("--static-flow-thresh", type=float, default=1.2, help="75th-pct optical flow (px @ 2fps) below which frames count as stationary")
    ap.add_argument("--min-static-sec", type=float, default=8.0, help="Minimum continuous seconds below threshold to drop as a rest stop")
    ap.add_argument("--manifest-only", action="store_true", help="Scan & write manifest + plot without encoding mp4s")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    vid_stem = args.video.stem
    dur, w, h, fps = probe_video_duration(args.video)
    print(f"Scanning {args.video.name}: {w}x{h} @ {fps:.2f} fps, duration={dur/60:.2f} min ({dur:.1f}s)", flush=True)

    t0 = time.time()
    metrics = scan_video_2fps(args.video, scan_fps=2.0)
    print(f"Scan finished in {time.time()-t0:.1f}s ({len(metrics['times'])} frames @ 2 fps)", flush=True)

    spans, is_cut, is_static, valid = detect_cuts_and_valid_spans(
        metrics, dur, video_path=args.video, scan_fps=2.0,
        trim_start=args.trim_start, trim_end=args.trim_end,
        static_flow_thresh=args.static_flow_thresh, min_static_sec=args.min_static_sec,
    )
    chunks = slice_chunks(spans, metrics, scan_fps=2.0, chunk_sec=args.chunk_sec, overlap_sec=args.overlap_sec, min_chunk_sec=args.min_chunk_sec)

    for ch in chunks:
        s_int, e_int = int(round(ch["start_s"])), int(round(ch["end_s"]))
        ch["chunk_name"] = f"{vid_stem}_c{ch['chunk_idx']:03d}_{s_int:04d}_{e_int:04d}"
        ch["mp4_relpath"] = f"clips/{ch['chunk_name']}.mp4"

    cut_idxs = np.where(is_cut)[0]
    detected_cuts = [
        {
            "time_s": round(float(metrics["times"][i]), 2),
            "timestamp": f"{int(metrics['times'][i] // 60):02d}:{metrics['times'][i] % 60:04.1f}",
            "hist_corr": round(float(metrics["hist_corr"][i]), 3),
            "luma_mad": round(float(metrics["luma_mad"][i]), 1),
        }
        for i in cut_idxs
    ]

    manifest = {
        "video_name": vid_stem,
        "source_video": str(args.video.resolve()),
        "width": w,
        "height": h,
        "source_fps": round(fps, 3),
        "duration_s": round(dur, 2),
        "trim_start_s": args.trim_start,
        "trim_end_s": args.trim_end,
        "chunk_sec": args.chunk_sec,
        "overlap_sec": args.overlap_sec,
        "out_fps": args.out_fps,
        "num_detected_cuts": int(len(detected_cuts)),
        "detected_cuts": detected_cuts,
        "stationary_dropped_s": round(float(is_static.sum() / 2.0), 1),
        "valid_walking_s": round(float(valid.sum() / 2.0), 1),
        "num_continuous_spans": len(spans),
        "num_chunks": len(chunks),
        "chunks": chunks,
    }
    manifest_path = args.out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    save_timeline_plot(args.out_dir / "preprocess_timeline.png", vid_stem, dur, metrics, is_cut, is_static, valid, chunks, args.trim_start, args.trim_end, static_flow_thresh=args.static_flow_thresh)

    print(f"Detected {manifest['num_detected_cuts']} hard cuts, dropped {manifest['stationary_dropped_s']:.1f}s stationary rest stops", flush=True)
    print(f"Kept {manifest['valid_walking_s']/60:.1f} min across {len(spans)} continuous spans -> {len(chunks)} chunks", flush=True)
    print(f"Saved {manifest_path} and {args.out_dir / 'preprocess_timeline.png'}", flush=True)

    if not args.manifest_only:
        clips_dir = args.out_dir / "clips"
        clips_dir.mkdir(parents=True, exist_ok=True)
        t_enc = time.time()
        for ch in chunks:
            out_mp4 = args.out_dir / ch["mp4_relpath"]
            if out_mp4.exists() and out_mp4.stat().st_size > 100_000:
                continue
            encode_chunk(args.video, out_mp4, ch["start_s"], ch["duration_s"], out_fps=args.out_fps)
        print(f"Encoded {len(chunks)} chunks @ {args.out_fps} fps in {time.time()-t_enc:.1f}s", flush=True)


if __name__ == "__main__":
    main()
