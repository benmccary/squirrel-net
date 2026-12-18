#!/usr/bin/env python3
"""Desktop-side photo classifier for squirrel cam.

Watches photos/inbox/, classifies each with YOLO, moves to squirrels/ or not-squirrels/.
Runs as a persistent service on the desktop.
"""

import argparse
import logging
import shutil
import sys
import time
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger(__name__)

# Paths — relative to this file's project root
PROJECT_ROOT = Path(__file__).resolve().parent
INBOX = PROJECT_ROOT / "photos" / "inbox"
SQUIRRELS_DIR = PROJECT_ROOT / "photos" / "squirrels"
NOT_SQUIRRELS_DIR = PROJECT_ROOT / "photos" / "not-squirrels"
MODEL_PATH = PROJECT_ROOT / "yolov8n-oiv7.pt"

# Squirrel confidence threshold (lower = more permissive)
CONFIDENCE_THRESHOLD = 0.4


def ensure_dirs():
    for d in [INBOX, SQUIRRELS_DIR, NOT_SQUIRRELS_DIR]:
        d.mkdir(parents=True, exist_ok=True)


def classify_image(model, img_path: Path) -> dict[str, float]:
    """Run YOLO inference and return {class_name: confidence} for top results."""
    from ultralytics import YOLO as YoloLoader
    # Re-load if needed — only one model should be loaded per process
    results = model(img_path, verbose=False)
    detections = {}
    for result in results:
        boxes = result.boxes
        if boxes is not None:
            confs = boxes.conf.tolist()
            cls_ids = boxes.cls.tolist()
            names = result.names
            for conf, cls_id in zip(confs, cls_ids):
                name = names.get(int(cls_id), str(int(cls_id)))
                detections[name] = max(detections.get(name, 0), float(conf))
    return detections


def process_photo(filepath: Path, model) -> Path | None:
    """Classify a photo and move it to squirrels/ or not-squirrels/. Returns new path."""
    log.info("Processing %s", filepath.name)
    try:
        detections = classify_image(model, filepath)
    except Exception as e:
        log.error("Classification failed for %s: %s — leaving in inbox", filepath.name, e)
        return None

    # Check if any squirrel class was detected with high enough confidence
    squirrel_score = 0.0
    for cls_name, conf in detections.items():
        if "squirrel" in cls_name.lower():
            squirrel_score = max(squirrel_score, conf)

    target_dir = SQUIRRELS_DIR if squirrel_score >= CONFIDENCE_THRESHOLD else NOT_SQUIRRELS_DIR
    target = target_dir / filepath.name

    try:
        shutil.move(str(filepath), str(target))
        log.info("  -> %s (squirrel=%.2f, detections=%s)",
                 target.name, squirrel_score, detections)
        return target
    except Exception as e:
        log.error("Failed to move %s: %s", filepath.name, e)
        return None


def poll_loop(interval: float = 5.0):
    """Simple polling loop — no extra dependencies needed."""
    ensure_dirs()

    # Collect already-processed photos (existing dirs may have photos from archive/homegrown)
    existing = set()
    for d in [SQUIRRELS_DIR, NOT_SQUIRRELS_DIR]:
        if d.exists():
            for f in d.iterdir():
                existing.add(f.stem.encode())

    log.info("Watching %s (interval=%ss, threshold=%.1f)", INBOX, interval, CONFIDENCE_THRESHOLD)
    log.info("Ignoring %d previously classified photos", len(existing))

    model = None
    try:
        from ultralytics import YOLO
        model = YOLO(str(MODEL_PATH))
        log.info("Loaded model from %s", MODEL_PATH)
    except Exception as e:
        log.error("Failed to load model: %s — aborting", e)
        sys.exit(1)

    while True:
        if not INBOX.exists():
            ensure_dirs()

        current = set()
        for f in sorted(INBOX.iterdir()):
            if f.is_file() and f.name.lower().endswith(('.jpg', '.jpeg', '.png')):
                current.add(f)

        processed_count = 0
        for filepath in list(current):
            if filepath.stem.encode() in existing:
                continue

            result = process_photo(filepath, model)
            if result:
                existing.add(filepath.stem.encode())
                processed_count += 1

        # Clean up stale files older than 1 hour (failed transfers)
        cutoff = time.time() - 3600
        for f in INBOX.iterdir():
            if f.is_file() and f.stat().st_mtime < cutoff:
                log.debug("Removing stale inbox file: %s", f.name)
                f.unlink()

        if processed_count > 0:
            log.info("Classified %d new photos this pass", processed_count)

        time.sleep(interval)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Desktop squirrel photo classifier")
    parser.add_argument("--interval", type=float, default=5.0, help="Seconds between polls (default: 5)")
    parser.add_argument("--threshold", type=float, default=CONFIDENCE_THRESHOLD, help="Squirrel confidence threshold")
    args = parser.parse_args()

    try:
        poll_loop(args.interval)
    except KeyboardInterrupt:
        log.info("Stopped by user")
