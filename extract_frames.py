#!/usr/bin/env python3
"""Pull still frames out of video clips (phone or camera recordings) so they can be ingested as photos.

Usage (inside the container):
  python3 /app/extract_frames.py /data/videos --every 0.5
  python3 /app/extract_frames.py /data/videos/feeder1.mp4 --out /data/frames --every 1

Then:  docker compose run --rm squirrelid ingest /data/frames

Each frame's file time is set to (video start + position in the video), so ingest and the Visits tab see
the frames in the right order. The video start is estimated as the video's modified time minus its length;
pass --start "2026-11-21 14:05" to set it explicitly.
"""
import argparse
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

VIDEO_EXT = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}
DATA = Path(os.environ.get("SQUIRREL_DATA", "/data"))


def videos_in(paths):
    for p in map(Path, paths):
        if p.is_dir():
            yield from sorted(f for f in p.rglob("*") if f.suffix.lower() in VIDEO_EXT)
        elif p.suffix.lower() in VIDEO_EXT:
            yield p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="video files or folders of videos")
    ap.add_argument("--out", default=str(DATA / "frames"))
    ap.add_argument("--every", type=float, default=0.5, help="seconds between candidate frames")
    ap.add_argument("--min-change", type=float, default=6.0,
                    help="skip a frame unless it differs from the last saved one by this much "
                         "(mean gray difference, 0-255). 0 keeps every candidate frame.")
    ap.add_argument("--max-per-video", type=int, default=400)
    ap.add_argument("--start", help='video start time, e.g. "2026-11-21 14:05" (only valid for one video)')
    ap.add_argument("--quality", type=int, default=95)
    args = ap.parse_args()

    vids = list(videos_in(args.paths))
    if not vids:
        sys.exit("No video files found.")
    if args.start and len(vids) > 1:
        sys.exit("--start only makes sense with a single video.")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    total = 0
    for v in vids:
        cap = cv2.VideoCapture(str(v))
        if not cap.isOpened():
            print(f"skip {v.name}: cannot open")
            continue
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration = n_frames / fps if n_frames else 0.0
        if args.start:
            start = datetime.fromisoformat(args.start).timestamp()
        else:
            start = v.stat().st_mtime - duration
        step = max(1, round(args.every * fps))
        saved, last_small, idx = 0, None, 0
        while saved < args.max_per_video:
            if not cap.grab():
                break
            if idx % step == 0:
                ok, frame = cap.retrieve()
                if ok:
                    small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (32, 32)).astype(np.float32)
                    if (last_small is None or args.min_change <= 0
                            or float(np.abs(small - last_small).mean()) >= args.min_change):
                        path = out / f"{v.stem}_{idx:06d}.jpg"
                        cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, args.quality])
                        t = start + idx / fps
                        os.utime(path, (t, t))
                        last_small = small
                        saved += 1
            idx += 1
        cap.release()
        total += saved
        print(f"{v.name}: {saved} frame(s) kept ({duration:.0f}s video, started "
              f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(start))})")
    print(f"{total} frame(s) written to {out}")


if __name__ == "__main__":
    main()
