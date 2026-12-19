#!/usr/bin/env python3
"""Classify inbox photos as animals (squirrels etc.) or not using YOLO via Docker.

Runs the squirrel-detector container which loads YOLO11x and detects COCO animal classes.
Photos with any animal detection go to squirrels/; others go to not-squirrels/.

Usage:
    python3 classify_squirrels.py              # classify all in inbox (one-shot)
    python3 classify_squirrels.py --watch      # poll every N seconds (default 60)
    python3 classify_squirrels.py --run        # alias for one-shot

Docker runs YOLO on GPU. First run downloads yolo11x.pt (~257MB) and caches it.
"""

import argparse
import json
import logging
import shutil
import subprocess
import sys
import time
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent
INBOX = PROJECT_ROOT / "photos" / "inbox"
SQUIRRELS_DIR = PROJECT_ROOT / "photos" / "squirrels"
NOT_SQUIRRELS_DIR = PROJECT_ROOT / "photos" / "not-squirrels"

DOCKER_IMAGE = "squirrel-detector:latest"
CONFIDENCE_THRESHOLD = 0.15


def ensure_dirs():
    for d in [INBOX, SQUIRRELS_DIR, NOT_SQUIRRELS_DIR]:
        d.mkdir(parents=True, exist_ok=True)


# -- Docker helper --

DOCKER_RUN_CMD = [
    "docker", "run", "--rm",
    "--device", "/dev/kfd",
    "--device", "/dev/dri", "--group-add", "992",
    "--ipc", "host", "--cap-add", "SYS_PTRACE",
    "--security-opt", "seccomp=unconfined",
]


def run_detector(inbox_dir: Path, squirrels_dir: Path, not_squirrels_dir: Path) -> dict:
    """Run squirrel-detector via Docker to classify all photos in inbox."""
    ensure_dirs()

    jpg_files = sorted(f for f in inbox_dir.iterdir()
                       if f.is_file() and f.suffix.lower() in ('.jpg', '.jpeg', '.png'))
    if not jpg_files:
        log.info("Nothing to classify — inbox is empty")
        return {"squirrels": 0, "not-squirrels": 0}

    log.info("Classifying %d photos with YOLO11x...", len(jpg_files))

    cmd = DOCKER_RUN_CMD + [
        "--entrypoint", "python3",  # override squirrelid.py entrypoint from base image
        "-v", f"{inbox_dir}:{str(inbox_dir)}",
        "-v", f"{squirrels_dir}:{str(squirrels_dir)}",
        "-v", f"{not_squirrels_dir}:{str(not_squirrels_dir)}",
        DOCKER_IMAGE,
        "/app/detect.py",
        "--inbox", str(inbox_dir),
        "--squirrels", str(squirrels_dir),
        "--not-squirrels", str(not_squirrels_dir),
        "--conf", str(CONFIDENCE_THRESHOLD),
    ]

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if result.stderr:
        for line in result.stderr.strip().split('\n'):
            log.debug(line)

    results = {"squirrels": 0, "not-squirrels": 0}
    for line in (result.stdout or "").strip().split('\n'):
        try:
            data = json.loads(line.strip())
            if isinstance(data, dict):
                for k in ('squirrels', 'not-squirrels'):
                    results[k] = data.get(k, 0)
        except json.JSONDecodeError:
            continue

    return results


def one_shot():
    """Classify all photos in inbox once."""
    if not INBOX.exists():
        log.error("Inbox does not exist: %s", INBOX)
        sys.exit(1)

    results = run_detector(INBOX, SQUIRRELS_DIR, NOT_SQUIRRELS_DIR)
    print(json.dumps(results, indent=2))


def watch(interval: float = 60):
    """Poll inbox every N seconds."""
    log.info("Watching for new photos every %ds", int(interval))
    seen = set()

    while True:
        jpg_files = sorted(f for f in INBOX.iterdir()
                           if f.is_file() and f.suffix.lower() in ('.jpg', '.jpeg', '.png'))
        new_files = [f for f in jpg_files if f not in seen]

        if new_files:
            log.info("Found %d new photo(s)", len(new_files))
            results = run_detector(INBOX, SQUIRRELS_DIR, NOT_SQUIRRELS_DIR)
            print(json.dumps(results, indent=2))
            seen.update(jpg_files)

        time.sleep(interval)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Classify squirrel cam photos using YOLO via Docker")
    parser.add_argument("--watch", action="store_true", help="Poll inbox every N seconds")
    parser.add_argument("--interval", type=float, default=60.0, help="Seconds between polls (default: 60)")
    args = parser.parse_args()

    if args.watch:
        watch(args.interval)
    else:
        one_shot()
