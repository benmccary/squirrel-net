"""Fast YOLO-based squirrel detection script (runs inside Docker container).

Usage:
    docker run --rm ... squirrel-detector \
        detect --photos /photos --inbox /photos/inbox \
        --squirrels /photos/squirrels --not-squirrels /photos/not-squirrels

Or for a single image:
    docker run --rm -v ./photo.jpg:/img.jpg ... squirrel-detector \
        detect-single --image /img.jpg --query "a photo of a squirrel"
"""

import argparse
import json
import logging
import os
import shutil
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

try:
    from ultralytics import YOLO
    print(f"YOLO {YOLO.__module__} OK", file=sys.stderr)
except ImportError as e:
    print(f"YOLO import failed: {e}", file=sys.stderr)
    sys.exit(1)


# COCO animal classes that YOLO11x can detect (class_index -> name)
ANIMAL_CLASSES = {
    14: "bird",
    15: "cat",
    16: "dog",
    19: "horse",
    20: "sheep",
    21: "cow",
    22: "elephant",
    23: "bear",
    24: "zebra",
    25: "giraffe",
}

def detect_squirls(
    inbox_path: str = "/photos/inbox",
    squirrels_dir: str = "/photos/squirrels",
    not_squirrels_dir: str = "/photos/not-squirrels",
    conf_threshold: float = 0.3,
    imgsz: int = 640,
):
    """Detect animals in inbox photos using YOLO11x.

    Filters for COCO animal classes only (bird, cat, dog, horse, sheep, cow,
    bear, zebra, giraffe). Photos with no animal detected go to not-squirrels.
    This is a broad wildlife filter — for species-level squirrel ID use OWLv2
    with custom labels later.
    """

    # Load pretrained model once (cached after first run)
    log.info("Loading YOLO11x model...")
    model = YOLO("yolo11x.pt")
    log.info("Model loaded. Running detection...")

    # Ensure output dirs exist
    for d in [inbox_path, squirrels_dir, not_squirrels_dir]:
        Path(d).mkdir(parents=True, exist_ok=True)

    inbox = Path(inbox_path)
    jpg_files = sorted(f for f in inbox.iterdir() if f.is_file() and f.suffix.lower() in ('.jpg', '.jpeg', '.png'))

    if not jpg_files:
        log.info("Inbox is empty")
        return {}

    results = {"squirrels": 0, "not-squirrels": 0}

    for filepath in jpg_files:
        # Run detection — YOLO runs on GPU at ~1-3 seconds per image (vs OWLv2's ~5 minutes)
        det_results = model(filepath, task='detect', conf=conf_threshold, imgsz=imgsz, verbose=False)

        has_animal = False
        for r in det_results:
            if r.boxes is not None and len(r.boxes) > 0:
                for box in r.boxes:
                    cls_id = int(box.cls)
                    conf_score = float(box.conf)
                    cls_name = r.names.get(cls_id, str(cls_id))

                    # Only keep photos where an animal was detected (not people, cars, etc.)
                    if cls_id in ANIMAL_CLASSES and conf_score >= conf_threshold:
                        has_animal = True
                        log.info("  %s: %s @ %.2f", filepath.name, cls_name, conf_score)

        target_dir = squirrels_dir if has_animal else not_squirrels_dir
        target = Path(target_dir) / filepath.name

        try:
            shutil.move(str(filepath), str(target))
            label = "squirrels" if has_animal else "not-squirrels"
            results[label] += 1
            log.info("  -> %s/%s", label, filepath.name)
        except Exception as e:
            log.error("Failed to move %s: %s", filepath.name, e)

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YOLO-based squirrel detection")
    parser.add_argument("--photos", help="Root photos dir (contains inbox/)")
    parser.add_argument("--inbox", default="/photos/inbox")
    parser.add_argument("--squirrels", default="/photos/squirrels")
    parser.add_argument("--not-squirrels", default="/photos/not-squirrels")
    parser.add_argument("--conf", type=float, default=0.3)
    args = parser.parse_args()

    results = detect_squirls(
        inbox_path=args.inbox,
        squirrels_dir=args.squirrels,
        not_squirrels_dir=args.not_squirrels,
        conf_threshold=args.conf,
    )
    print(json.dumps(results, indent=2))
