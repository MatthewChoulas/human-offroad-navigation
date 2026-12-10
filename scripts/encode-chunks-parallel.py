#!/usr/bin/env python3
"""Encode 10-fps H.264 chunks in parallel from a preprocess-hiking-videos.py manifest.json."""
import argparse
import concurrent.futures
import json
import subprocess
import time
from pathlib import Path
import imageio_ffmpeg


def encode_one(args_tuple):
    ffmpeg_exe, src_video, out_path, start_s, duration_s, out_fps, crf = args_tuple
    if out_path.exists() and out_path.stat().st_size > 100_000:
        return (out_path.name, True, "skipped")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.mp4")
    cmd = [
        ffmpeg_exe, "-y", "-hide_banner", "-loglevel", "error",
        "-ss", f"{start_s:.3f}",
        "-i", str(src_video),
        "-t", f"{duration_s:.3f}",
        "-r", f"{out_fps}",
        "-c:v", "libx264", "-preset", "fast", "-crf", str(crf),
        "-pix_fmt", "yuv420p", "-an",
        "-threads", "4",
        str(tmp_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        return (out_path.name, False, res.stderr.strip())
    tmp_path.rename(out_path)
    return (out_path.name, True, f"{out_path.stat().st_size / 1e6:.1f} MB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("chunk_dir", type=Path, help="Directory containing manifest.json")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--crf", type=int, default=20)
    args = ap.parse_args()

    manifest_path = args.chunk_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    src_video = Path(manifest["source_video"])
    out_fps = manifest.get("out_fps", 10.0)
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

    jobs = []
    for c in manifest["chunks"]:
        out_path = args.chunk_dir / c["mp4_relpath"]
        jobs.append((ffmpeg_exe, src_video, out_path, c["start_s"], c["duration_s"], out_fps, args.crf))

    t0 = time.time()
    ok = 0
    failed = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for name, success, msg in ex.map(encode_one, jobs):
            if success:
                ok += 1
            else:
                failed.append((name, msg))
    elapsed = time.time() - t0
    total_mb = sum((args.chunk_dir / c["mp4_relpath"]).stat().st_size for c in manifest["chunks"] if (args.chunk_dir / c["mp4_relpath"]).exists()) / 1e6
    print(f"{manifest['video_name']}: encoded {ok}/{len(jobs)} chunks in {elapsed:.1f}s (total {total_mb:.1f} MB)")
    if failed:
        for name, msg in failed:
            print(f"  FAILED {name}: {msg}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
