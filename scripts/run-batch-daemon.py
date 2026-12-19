#!/usr/bin/env python3
"""Hands-free wave orchestrator for the 200+ hour hiking video reconstruction pipeline.

Runs locally (recommended inside tmux + systemd-inhibit so laptop sleep never drops SSH):

    ssh -M -S /tmp/nexus-mchoulas-3 -o ControlPersist=24h -o ServerAliveInterval=60 -o ServerAliveCountMax=10 -fN mchoulas@nexusgamma00.umiacs.umd.edu
    systemd-inhibit --what=sleep --who="hiking-daemon" --why="Nexus batch pipeline" \
        .venv-reconstruction/bin/python scripts/run-batch-daemon.py \
        --csv data/video_list.csv --max-active-nexus 2 --prune-local-inputs

Loop behavior:
  1. Checks /tmp/nexus-mchoulas-3 SSH socket (pauses cleanly without crashing if dropped).
  2. Reaps any completed video on Nexus via pull-and-clean-nexus.sh --clean-remote.
  3. Uploads & submits ready local videos up to --max-active-nexus while keeping
     Nexus scratch free space >= --min-nexus-free-gb.
  4. While Nexus GPUs work, downloads, pre-filters, and encodes the next video locally
     (keeping up to --local-buffer videos pre-encoded and ready).
"""
import argparse
import csv
import json
import shutil
import subprocess
import time
from pathlib import Path

NEXUS_HOST = "mchoulas@nexusgamma00.umiacs.umd.edu"
NEXUS_PROJECT = "/fs/nexus-scratch/mchoulas/human-offroad-navigation"
CTRL_SOCK = "/tmp/nexus-mchoulas-3"
VENV_PY = ".venv-reconstruction/bin/python"
YTDLP = ".venv-reconstruction/bin/yt-dlp"


def log(msg: str):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def ssh_ok() -> bool:
    r = subprocess.run(
        ["ssh", "-S", CTRL_SOCK, "-O", "check", NEXUS_HOST],
        capture_output=True, text=True,
    )
    return r.returncode == 0


def wait_for_ssh():
    warned = False
    while not ssh_ok():
        if not warned:
            log(f"WAITING: SSH socket {CTRL_SOCK} is down. Reopen with:")
            log(f"  ssh -M -S {CTRL_SOCK} -o ControlPersist=24h -o ServerAliveInterval=60 -fN {NEXUS_HOST}")
            warned = True
        time.sleep(30)
    if warned:
        log("SSH socket reconnected! Resuming...")


def ssh_cmd(remote_cmd: str) -> str:
    wait_for_ssh()
    return subprocess.check_output(
        ["ssh", "-o", f"ControlPath={CTRL_SOCK}", NEXUS_HOST, remote_cmd],
        text=True,
    ).strip()


def nexus_free_gb() -> float:
    out = ssh_cmd("df -BG --output=avail /fs/nexus-scratch/mchoulas | tail -n 1")
    return float(out.strip().rstrip("G"))


def local_free_gb() -> float:
    target = Path("data/reconstructed")
    usage = shutil.disk_usage(target if target.exists() else ".")
    return usage.free / (1024 ** 3)


def is_locally_reconstructed(vid: str) -> bool:
    rdir = Path("data/reconstructed") / vid
    mpath = rdir / "manifest.json"
    if not mpath.exists():
        return False
    m = json.loads(mpath.read_text())
    total = m.get("num_chunks", 0)
    if total <= 0:
        return False
    done = len(list((rdir / "processed").glob("*/qc.json")))
    return done >= max(1, int(total * 0.90))


def is_locally_encoded(vid: str) -> bool:
    cdir = Path("data/chunks") / vid
    mpath = cdir / "manifest.json"
    if not mpath.exists():
        return False
    m = json.loads(mpath.read_text())
    total = m.get("num_chunks", 0)
    if total <= 0:
        return False
    clips = list((cdir / "clips").glob("*.mp4"))
    return len(clips) >= total


def local_chunk_count(vid: str) -> int:
    mpath = Path("data/chunks") / vid / "manifest.json"
    if not mpath.exists():
        return 0
    return int(json.loads(mpath.read_text()).get("num_chunks", 0))


def nexus_active_job_videos() -> set[str]:
    out = ssh_cmd("squeue -u $USER -h -o '%j'")
    active = set()
    for line in out.splitlines():
        name = line.strip()
        if name.startswith("cal-") or name.startswith("proc-"):
            active.add(name.split("-", 1)[1][:8])
    return active


def nexus_chunk_dirs() -> list[str]:
    out = ssh_cmd(f"ls -1 {NEXUS_PROJECT}/chunks 2>/dev/null || true")
    return [x.strip() for x in out.splitlines() if x.strip()]


def video_has_active_job(vid: str, active_prefixes: set[str]) -> bool:
    return any(vid.startswith(p) or p.startswith(vid[:4]) for p in active_prefixes)


def prepare_local_video(vid: str, url: str, workers: int, crf: int, cookies: Path | None = None) -> str:
    """Returns 'ok', 'skip', or 'auth_blocked'."""
    if is_locally_encoded(vid):
        return "ok"
    vpath = Path("data/videos") / f"{vid}.mp4"
    vpath.parent.mkdir(parents=True, exist_ok=True)
    if not vpath.exists():
        log(f"[{vid}] Downloading 1080p MP4 from {url}...")
        cmd = [YTDLP, "--no-playlist"]
        if cookies is not None:
            cmd += ["--cookies", str(cookies)]
        cmd += [
            "-f", "bestvideo[height<=1080][vcodec^=avc1][ext=mp4][protocol=https]/bestvideo[height<=1080][ext=mp4][protocol=https]/bestvideo[height<=1080][ext=mp4]/bestvideo[height<=1080]",
            "-o", str(vpath), url,
        ]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0 or not vpath.exists():
            err = (r.stderr or r.stdout or "").strip()
            if "Sign in to confirm" in err or "cookies" in err.lower():
                log(f"[{vid}] AUTH BLOCKED by YouTube (refresh --cookies file): {err.splitlines()[-1] if err else ''}")
                return "auth_blocked"
            log(f"[{vid}] ERROR: yt-dlp failed; skipping video. {err.splitlines()[-1] if err else ''}")
            return "skip"

    cdir = Path("data/chunks") / vid
    if not (cdir / "manifest.json").exists():
        log(f"[{vid}] Pre-filtering & generating manifest...")
        r = subprocess.run([
            VENV_PY, "scripts/preprocess-hiking-videos.py",
            "--video", str(vpath), "--out-dir", str(cdir), "--manifest-only",
        ])
        if r.returncode != 0:
            log(f"[{vid}] ERROR: preprocess failed; skipping.")
            return "skip"

    log(f"[{vid}] Encoding {local_chunk_count(vid)} chunks (workers={workers}, crf={crf})...")
    r = subprocess.run([
        VENV_PY, "scripts/encode-chunks-parallel.py",
        str(cdir), "--workers", str(workers), "--crf", str(crf),
    ])
    return "ok" if r.returncode == 0 else "skip"


def nexus_video_qc_count(vid: str) -> int:
    out = ssh_cmd(f"ls {NEXUS_PROJECT}/chunks/{vid}/processed/*/qc.json 2>/dev/null | wc -l")
    return int(out.strip() or "0")


def nexus_reserved_gb(active_vids: list[str]) -> float:
    """Estimate future scratch growth from videos currently running on Nexus."""
    reserved = 0.0
    for vid in active_vids:
        total = local_chunk_count(vid)
        if total <= 0:
            try:
                out = ssh_cmd(
                    f"python3 -c \"import json; print(json.load(open('{NEXUS_PROJECT}/chunks/{vid}/manifest.json'))['num_chunks'])\""
                )
                total = int(out.strip())
            except Exception:
                total = 100
        done = nexus_video_qc_count(vid)
        remaining_chunks = max(0, total - done)
        reserved += remaining_chunks * 0.16
    return reserved


def upload_and_submit(vid: str, max_conc: int, already_on_nexus: bool = False) -> bool:
    wait_for_ssh()
    try:
        if already_on_nexus:
            log(f"[{vid}] Syncing any missing chunks to existing Nexus dir...")
        else:
            log(f"[{vid}] Uploading chunks to Nexus...")
        subprocess.run([
            "rsync", "-av", "-e", f"ssh -o ControlPath={CTRL_SOCK}",
            f"data/chunks/{vid}/",
            f"{NEXUS_HOST}:{NEXUS_PROJECT}/chunks/{vid}/",
        ], check=True)
        log(f"[{vid}] Submitting Stage A + Stage B (multi-pool, %{max_conc})...")
        r = subprocess.run(
            ["ssh", "-o", f"ControlPath={CTRL_SOCK}", NEXUS_HOST,
             f"bash {NEXUS_PROJECT}/scripts/submit-hiking-batch.sh {NEXUS_PROJECT}/chunks/{vid} {max_conc}"],
            capture_output=True, text=True, check=True,
        )
        for line in r.stdout.splitlines():
            log(f"  {line}")
        return True
    except subprocess.CalledProcessError as e:
        err = (e.stderr or e.stdout or str(e)).strip()
        log(f"[{vid}] WARNING: upload/submit failed (will retry next poll): {err}")
        return False


def reap_finished_on_nexus(prune_local_inputs: bool):
    active_prefixes = nexus_active_job_videos()
    for vid in nexus_chunk_dirs():
        if video_has_active_job(vid, active_prefixes):
            continue
        # Check if processed dir exists on Nexus (meaning it ran)
        n_qc = nexus_video_qc_count(vid)
        if n_qc == 0:
            continue
        log(f"[{vid}] Finished on Nexus ({n_qc} chunks) -> pulling & cleaning remote...")
        r = subprocess.run(["bash", "scripts/pull-and-clean-nexus.sh", vid, "--clean-remote"])
        if r.returncode != 0:
            log(f"[{vid}] WARNING: pull-and-clean exited with code {r.returncode}; keeping remote dir for inspection.")
            continue
        if prune_local_inputs:
            raw_mp4 = Path("data/videos") / f"{vid}.mp4"
            clips_dir = Path("data/chunks") / vid / "clips"
            if raw_mp4.exists():
                raw_mp4.unlink()
            if clips_dir.exists():
                shutil.rmtree(clips_dir)
            log(f"[{vid}] Pruned local raw video & clips to save disk space.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, default=Path("data/video_list.csv"))
    ap.add_argument("--videos", nargs="*", help="Optional subset of video IDs to process")
    ap.add_argument("--max-active-nexus", type=int, default=4)
    ap.add_argument("--min-nexus-free-gb", type=float, default=28.0)
    ap.add_argument("--min-local-free-gb", type=float, default=25.0)
    ap.add_argument("--local-buffer", type=int, default=4, help="How many upcoming videos to keep pre-encoded locally")
    ap.add_argument("--max-conc", type=int, default=32)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--crf", type=int, default=22)
    ap.add_argument("--cookies", type=Path, default=None, help="Path to YouTube cookies.txt for yt-dlp")
    ap.add_argument("--prune-local-inputs", action="store_true", help="Delete local raw mp4 & clips/ after reconstruction is pulled")
    ap.add_argument("--poll-sec", type=int, default=60)
    args = ap.parse_args()

    queue = []
    with args.csv.open() as f:
        for row in csv.DictReader(f):
            vid = row["video_id"].strip()
            if args.videos and vid not in args.videos:
                continue
            queue.append((vid, row["url"].strip()))

    log(f"Loaded {len(queue)} videos from {args.csv}")
    failed = set()

    while True:
        wait_for_ssh()
        reap_finished_on_nexus(args.prune_local_inputs)

        remaining = [(v, u) for v, u in queue if not is_locally_reconstructed(v) and v not in failed]
        if not remaining:
            log("ALL VIDEOS COMPLETE!")
            break

        on_nexus = set(nexus_chunk_dirs())
        active_prefixes = nexus_active_job_videos()
        active_on_nexus = [v for v in on_nexus if video_has_active_job(v, active_prefixes)]
        free_nx = nexus_free_gb()
        reserved_nx = nexus_reserved_gb(active_on_nexus)
        eff_free_nx = free_nx - reserved_nx
        free_loc = local_free_gb()
        log(
            f"Status: {len(queue) - len(remaining)}/{len(queue)} done | "
            f"active on Nexus: {active_on_nexus} | "
            f"Nexus free: {free_nx:.0f}GB (eff {eff_free_nx:.0f}GB after {reserved_nx:.0f}GB reserved) | "
            f"Local free: {free_loc:.0f}GB"
        )

        # 1. Submit any already-encoded local video (including previously uploaded unsubmitted ones)
        submitted = False
        if len(active_on_nexus) < args.max_active_nexus:
            for vid, _ in remaining:
                if vid in active_on_nexus or not is_locally_encoded(vid):
                    continue
                already_uploaded = vid in on_nexus
                if already_uploaded and nexus_video_qc_count(vid) > 0:
                    continue  # already ran (e.g. awaiting manual inspection after partial pull failure)
                per_chunk_gb = 0.16 if already_uploaded else 0.22
                est_need_gb = max(args.min_nexus_free_gb, local_chunk_count(vid) * per_chunk_gb + 10.0)
                if eff_free_nx >= est_need_gb:
                    if upload_and_submit(vid, args.max_conc, already_on_nexus=already_uploaded):
                        submitted = True
                    break
                else:
                    log(
                        f"[{vid}] Waiting for Nexus space "
                        f"(need ~{est_need_gb:.0f}GB, eff free {eff_free_nx:.0f}GB / raw {free_nx:.0f}GB)"
                    )
                    break

        if submitted:
            continue

        # 2. Pre-encode upcoming videos locally while Nexus GPUs work
        #    Prioritize videos whose .mp4 is already on disk (e.g. relayed from laptop)
        #    before attempting yt-dlp downloads that may be auth-blocked.
        encoded_ready = [v for v, _ in remaining if v not in on_nexus and is_locally_encoded(v)]
        if len(encoded_ready) < args.local_buffer and free_loc >= args.min_local_free_gb:
            candidates = [
                (vid, url) for vid, url in remaining
                if vid not in on_nexus and not is_locally_encoded(vid)
            ]
            candidates.sort(key=lambda vu: 0 if (Path("data/videos") / f"{vu[0]}.mp4").exists() else 1)
            for vid, url in candidates:
                status = prepare_local_video(vid, url, args.workers, args.crf, cookies=args.cookies)
                if status == "skip":
                    failed.add(vid)
                elif status == "auth_blocked":
                    log("Pausing 120s so videos aren't skipped while waiting for relayed .mp4 / cookies...")
                    time.sleep(120)
                break
            continue

        time.sleep(args.poll_sec)


if __name__ == "__main__":
    main()
