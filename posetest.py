#!/usr/bin/env python3
"""Try a pretrained four-legged-animal pose model (DeepLabCut SuperAnimal-Quadruped) on your squirrel photos.

Usage (see run_posetest.sh):  python3 /app/posetest.py /photos/homegrown_dataset

It does NOT identify squirrels. It only checks whether the model can find body landmarks (nose, eyes, ears,
tail base, tail end ...) on squirrels. If it can, those landmarks can be used to crop the same body part in
every photo and compare like with like.

Output
  - labeled pictures in <out>/labeled/ : open them and check whether the dots sit on the right body parts
  - a table with the model's confidence (0-1) for the landmarks that matter for squirrels
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
# Landmark names of SuperAnimal-Quadruped, in the model's order (from DeepLabCut's project config).
BODYPARTS = ["nose", "upper_jaw", "lower_jaw", "mouth_end_right", "mouth_end_left", "right_eye",
             "right_earbase", "right_earend", "right_antler_base", "right_antler_end", "left_eye",
             "left_earbase", "left_earend", "left_antler_base", "left_antler_end", "neck_base", "neck_end",
             "throat_base", "throat_end", "back_base", "back_end", "back_middle", "tail_base", "tail_end",
             "front_left_thai", "front_left_knee", "front_left_paw", "front_right_thai", "front_right_knee",
             "front_right_paw", "back_left_paw", "back_left_thai", "back_right_thai", "back_left_knee",
             "back_right_knee", "back_right_paw", "belly_bottom", "body_middle_right", "body_middle_left"]
FACE = ["nose", "right_eye", "left_eye", "right_earbase", "left_earbase"]
TAIL = ["tail_base", "tail_end"]
BODY = ["neck_base", "back_middle", "back_base", "belly_bottom"]


def best_individual(pred):
    """(n_bodyparts, 3) array [x, y, confidence] for the most confident animal, or None."""
    arr = np.asarray(pred.get("bodyparts", []), dtype=float)
    if arr.size == 0:
        return None
    if arr.ndim == 2:
        arr = arr[None]
    if arr.shape[1] != len(BODYPARTS):
        return None
    return arr[int(np.argmax(arr[:, :, 2].mean(axis=1)))]


def group_conf(kp, names):
    idx = [BODYPARTS.index(n) for n in names]
    return float(np.mean(kp[idx, 2]))


def summarize(preds, labels):
    print(f"{'photo':28s} {'face':>5s} {'tail':>5s} {'body':>5s}   nose  tail_base  tail_end")
    rows = []
    for path, pred in preds.items():
        kp = best_individual(pred)
        name = f"{labels.get(path, '')}/{Path(path).name}"[:28]
        if kp is None:
            print(f"{name:28s}  (no animal found)")
            continue
        g = (group_conf(kp, FACE), group_conf(kp, TAIL), group_conf(kp, BODY))
        rows.append(g)
        c = lambda n: kp[BODYPARTS.index(n), 2]  # noqa: E731
        print(f"{name:28s} {g[0]:5.2f} {g[1]:5.2f} {g[2]:5.2f}   {c('nose'):.2f}  {c('tail_base'):.2f}      {c('tail_end'):.2f}")
    if rows:
        m = np.mean(rows, axis=0)
        print(f"\nAverage confidence: face {m[0]:.2f}, tail {m[1]:.2f}, body {m[2]:.2f}  "
              f"({len(rows)}/{len(preds)} photos had an animal found)")
    print("Confidence above ~0.6 usually means the dot is on the right spot, but LOOK AT THE PICTURES.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", help="folder of photos (subfolders are fine)")
    ap.add_argument("--out", default=os.environ.get("SQUIRREL_DATA", "/data") + "/posetest")
    ap.add_argument("--pose-threshold", type=float, default=0.1, help="lowest landmark confidence to draw")
    ap.add_argument("--bbox-threshold", type=float, default=0.3, help="lowest animal-detector confidence")
    args = ap.parse_args()

    files = sorted(f for f in Path(args.path).rglob("*") if f.suffix.lower() in IMG_EXT)
    if not files:
        sys.exit(f"No images under {args.path}")
    labels = {str(f): f.parent.name for f in files}
    try:
        from deeplabcut.pose_estimation_pytorch.apis import superanimal_analyze_images
    except Exception as e:  # missing package or a dependency clash: say so plainly
        sys.exit(f"Could not import DeepLabCut ({type(e).__name__}: {e}).\n"
                 "Use run_posetest.sh, which installs it for you, and paste me this message if it still fails.")
    out = Path(args.out)
    print(f"{len(files)} photos. The first run downloads the model weights (a few hundred MB).")
    preds = superanimal_analyze_images(
        superanimal_name="superanimal_quadruped", model_name="hrnet_w32",
        detector_name="fasterrcnn_resnet50_fpn_v2", images=[str(f) for f in files], max_individuals=1,
        out_folder=out / "labeled", pose_threshold=args.pose_threshold, bbox_threshold=args.bbox_threshold)
    print()
    summarize(preds, labels)
    print(f"\nLabeled pictures: {out / 'labeled'}   <- open these and check the dots")


if __name__ == "__main__":
    main()
