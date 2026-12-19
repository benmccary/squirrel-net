import argparse
import json
import logging
import shutil
from pathlib import Path
from ultralytics import YOLO
from PIL import Image

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

def detect_squirrel(model, image_path):
    image = Image.open(image_path).convert("RGB")
    w, h = image.size

    # Full image plus four overlapping crops
    crops = [image]

    crop_w = int(w * 0.6)
    crop_h = int(h * 0.6)

    for x in [0, w - crop_w]:
        for y in [0, h - crop_h]:
            crops.append(image.crop((x, y, x + crop_w, y + crop_h)))

    best_confidence = 0.0

    for crop in crops:
        results = model.predict(
            crop,
            conf=0.01,
            imgsz=640,
            verbose=False
        )

        for result in results:
            for box in result.boxes:
                name = result.names[int(box.cls[0])]

                if name.lower() == "squirrel":
                    confidence = float(box.conf[0])
                    best_confidence = max(best_confidence, confidence)

    return best_confidence


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inbox", default="/photos/inbox")
    parser.add_argument("--squirrels", default="/photos/squirrels")
    parser.add_argument("--not-squirrels", default="/photos/not-squirrels")
    parser.add_argument("--conf", type=float, default=0.15)
    args = parser.parse_args()

    inbox = Path(args.inbox)
    squirrels = Path(args.squirrels)
    not_squirrels = Path(args.not_squirrels)

    squirrels.mkdir(parents=True, exist_ok=True)
    not_squirrels.mkdir(parents=True, exist_ok=True)

    images = sorted(
        f for f in inbox.iterdir()
        if f.is_file() and f.suffix.lower() in (".jpg", ".jpeg", ".png")
    )

    counts = {"squirrels": 0, "not-squirrels": 0}

    if not images:
        print(json.dumps(counts))
        return

    log.info("Loading YOLOv8 Open Images V7")
    model = YOLO("/app/yolov8n-oiv7.pt")

    for image in images:
        try:
            score = detect_squirrel(model, image)

            is_squirrel = score >= args.conf
            destination = squirrels if is_squirrel else not_squirrels

            shutil.move(str(image), str(destination / image.name))

            label = "squirrels" if is_squirrel else "not-squirrels"
            counts[label] += 1

            log.info("%s: squirrel confidence %.3f -> %s",
                     image.name, score, label)

        except Exception:
            log.exception("Failed to classify %s; leaving in inbox", image.name)

    print(json.dumps(counts))


if __name__ == "__main__":
    main()
