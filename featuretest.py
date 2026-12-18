#!/usr/bin/env python3
"""Experiment: which features can tell two squirrels apart WITHOUT just matching their pose?

Usage (inside the container; see run_featuretest.sh):
  python3 /app/featuretest.py /photos/homegrown_dataset

The folder must contain one subfolder per squirrel (squirrel_a/, squirrel_b/, ...). Folder names are only
used to score the result, never shown to the model.

For every photo it:
  1. finds the squirrel and cuts it out (background replaced by flat grey), so scenery cannot help or hurt;
  2. looks for the tail and the face as separate parts;
  3. computes several kinds of features and scores each one.

Features compared
  global         whole-image DINOv2 fingerprint (what the project used so far; the pose-biased baseline)
  global_masked  the same, with the background removed
  patch          local fur-texture matching: every small patch of one squirrel is matched to its best
                 patch in the other. Does not care where on the body the texture sits, so it is far less
                 sensitive to pose than a single whole-image fingerprint.
  patch_tail     the same, using only the tail (only when both photos show a tail)
  patch_face     the same, using only the face
  color_rel      tail colour relative to the body colour in the same photo (lighting affects both)

Scores
  top1        the nearest other photo is the same squirrel
  AUC         1.0 = every same-squirrel pair scores above every different-squirrel pair, 0.5 = chance
  hard AUC    the pose test. Only pairs that the plain baseline found "similar-looking" but are DIFFERENT
              squirrels, versus pairs it found "unlike" but are the SAME squirrel. The baseline scores
              about 0.0-0.3 here by construction, so a feature scoring well here is not matching poses.
"""
import argparse
import itertools
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import squirrelid as sq

GREY = (124, 116, 104)
GRID = 32           # 448 px / 14 px patches
SIDE = GRID * 14
FEATURES = ["global", "global_masked", "patch", "patch_tail", "patch_face", "color_rel"]


# ----------------------------------------------------------------------------- image preparation
def grabcut_mask(crop):
    """Foreground mask (bool HxW) for a squirrel crop, using GrabCut seeded with the box itself."""
    import cv2
    arr = np.asarray(crop.convert("RGB"))[:, :, ::-1].copy()
    h, w = arr.shape[:2]
    scale = 320 / max(h, w)
    if scale < 1:
        arr = cv2.resize(arr, (max(8, int(w * scale)), max(8, int(h * scale))), interpolation=cv2.INTER_AREA)
    hh, ww = arr.shape[:2]
    m = np.full((hh, ww), cv2.GC_BGD, np.uint8)
    mx, my = max(1, int(ww * 0.04)), max(1, int(hh * 0.04))
    m[my:hh - my, mx:ww - mx] = cv2.GC_PR_FGD
    m[int(hh * .3):int(hh * .7), int(ww * .3):int(ww * .7)] = cv2.GC_FGD
    try:
        bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        cv2.grabCut(arr, m, None, bgd, fgd, 4, cv2.GC_INIT_WITH_MASK)
        fg = np.isin(m, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
    except cv2.error:
        fg = np.ones((hh, ww), np.uint8)
    frac = fg.mean()
    if frac < 0.08 or frac > 0.995:        # failed: keep the whole box rather than nothing
        fg = np.ones((hh, ww), np.uint8)
    fg = cv2.resize(fg, (crop.width, crop.height), interpolation=cv2.INTER_NEAREST)
    return fg.astype(bool)


def apply_mask(img, mask):
    arr = np.asarray(img.convert("RGB")).copy()
    arr[~mask] = GREY
    return Image.fromarray(arr)


def best_box(models, img, query, thr):
    old = sq.QUERY
    sq.QUERY = query
    try:
        boxes = models.detect(img, thr)
    finally:
        sq.QUERY = old
    return max(boxes, key=lambda b: b[4]) if boxes else None


class Photo:
    def __init__(self, path, label, n):
        self.path, self.label, self.n = path, label, n
        self.crop = self.mask = self.fg = None
        self.tail = self.face = None           # (box, crop_img, mask) or None
        self.emb = self.emb_masked = None
        self.patches = {}                      # "whole"/"tail"/"face" -> (n, d) array
        self.color = None


def prepare(models, photo, thr=0.1):
    img = sq.open_image(photo.path)
    box = best_box(models, img, sq.QUERY, thr)
    photo.found = box is not None
    crop = sq.crop_with_margin(img, box[:4], 0.05) if box else img
    photo.crop = crop
    photo.mask = grabcut_mask(crop)
    photo.fg = apply_mask(crop, photo.mask)
    for part, query in (("tail", "a squirrel tail"), ("face", "a squirrel face")):
        b = best_box(models, crop, query, thr)
        if b is None:
            continue
        x1, y1, x2, y2 = [int(round(v)) for v in b[:4]]
        if x2 - x1 < 12 or y2 - y1 < 12:
            continue
        pc = photo.fg.crop((x1, y1, x2, y2))
        pm = photo.mask[y1:y2, x1:x2]
        if pm.mean() < 0.1:
            continue
        setattr(photo, part, ((x1, y1, x2, y2), pc, pm))


# ----------------------------------------------------------------------------- features
def patch_set(models, img, mask):
    """DINOv2 patch features (n, d) for patches that mostly lie on the animal."""
    sq_img = sq.pad_square(img)
    side = max(img.size)
    m = np.zeros((side, side), np.float32)
    ox, oy = (side - img.width) // 2, (side - img.height) // 2
    m[oy:oy + img.height, ox:ox + img.width] = mask.astype(np.float32)
    feats = models.patches(sq_img)                           # (GRID*GRID, d)
    grid_m = np.asarray(Image.fromarray(m).resize((GRID, GRID), Image.BILINEAR)).reshape(-1)
    keep = grid_m >= 0.5
    if keep.sum() < 8:
        keep = np.ones_like(keep)
    return feats[keep]


def chamfer(a, b):
    """Mean over a's patches of the best cosine match in b, averaged both ways."""
    s = a @ b.T
    return float((s.max(axis=1).mean() + s.max(axis=0).mean()) / 2)


def lab_color(photo):
    """Tail colour minus body colour in the same photo (Lab), or None if there is no tail."""
    import cv2
    if photo.tail is None:
        return None
    (x1, y1, x2, y2), _, _ = photo.tail
    rgb = np.asarray(photo.crop.convert("RGB"), dtype=np.float32) / 255.0
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    in_tail = np.zeros(photo.mask.shape, bool)
    in_tail[y1:y2, x1:x2] = True
    tail, body = photo.mask & in_tail, photo.mask & ~in_tail
    if tail.sum() < 30 or body.sum() < 30:
        return None
    t, b = np.median(lab[tail], axis=0), np.median(lab[body], axis=0)
    return np.array([t[1] - b[1], t[2] - b[2], np.log((t[0] + 1) / (b[0] + 1)) * 30])


def build_matrices(models, photos):
    n = len(photos)
    nan = lambda: np.full((n, n), np.nan)  # noqa: E731
    mats = {f: nan() for f in FEATURES}

    for p in photos:
        p.patches["whole"] = patch_set(models, p.fg, p.mask)
        if p.tail:
            p.patches["tail"] = patch_set(models, p.tail[1], p.tail[2])
        if p.face:
            p.patches["face"] = patch_set(models, p.face[1], p.face[2])
        p.color = lab_color(p)

    for key in ("whole", "tail", "face"):                    # remove the shared "it is a squirrel" part
        have = [p for p in photos if key in p.patches]
        if not have:
            continue
        mean = np.concatenate([p.patches[key] for p in have]).mean(axis=0, keepdims=True)
        for p in have:
            v = p.patches[key] - mean
            p.patches[key] = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-8)

    raw = sq.center(np.stack([p.emb for p in photos]))
    msk = sq.center(np.stack([p.emb_masked for p in photos]))
    mats["global"], mats["global_masked"] = raw @ raw.T, msk @ msk.T

    cols = [p.color for p in photos if p.color is not None]
    scale = np.std(np.stack(cols), axis=0) + 1e-6 if len(cols) > 1 else np.ones(3)
    for i, j in itertools.combinations(range(n), 2):
        a, b = photos[i], photos[j]
        mats["patch"][i, j] = mats["patch"][j, i] = chamfer(a.patches["whole"], b.patches["whole"])
        for key, name in (("tail", "patch_tail"), ("face", "patch_face")):
            if key in a.patches and key in b.patches:
                mats[name][i, j] = mats[name][j, i] = chamfer(a.patches[key], b.patches[key])
        if a.color is not None and b.color is not None:
            mats["color_rel"][i, j] = mats["color_rel"][j, i] = -float(np.linalg.norm((a.color - b.color) / scale))
    return mats


# ----------------------------------------------------------------------------- scoring
def auc(pos, neg):
    if not len(pos) or not len(neg):
        return None
    pos, neg = np.asarray(pos)[:, None], np.asarray(neg)[None, :]
    return float(((pos > neg).sum() + 0.5 * (pos == neg).sum()) / (pos.size * neg.size))


def score_matrix(S, labels, G):
    """top1, AUC, hard (pose-controlled) AUC, and how many pairs / photos each used."""
    n = len(labels)
    same, diff, hs, hd = [], [], [], []
    pairs = [(i, j) for i, j in itertools.combinations(range(n), 2)]
    gvals = np.array([G[i, j] for i, j in pairs])
    gmed = float(np.median(gvals))
    for i, j in pairs:
        s = S[i, j]
        if np.isnan(s):
            continue
        is_same = labels[i] == labels[j]
        (same if is_same else diff).append(s)
        if is_same and G[i, j] < gmed:
            hs.append(s)           # same squirrel, but the baseline sees them as unlike (different pose)
        if not is_same and G[i, j] >= gmed:
            hd.append(s)           # different squirrels the baseline sees as alike (same pose)
    ok = total = 0
    for i in range(n):
        row = S[i].copy()
        row[i] = np.nan
        if np.all(np.isnan(row)):
            continue
        total += 1
        ok += labels[int(np.nanargmax(row))] == labels[i]
    return {"top1": ok / total if total else None, "n_top1": total, "auc": auc(same, diff),
            "hard": auc(hs, hd), "n_hard": (len(hs), len(hd)), "pairs": (len(same), len(diff))}


def nearest_table(S, photos):
    lines = []
    for i, p in enumerate(photos):
        row = S[i].copy()
        row[i] = np.nan
        if np.all(np.isnan(row)):
            lines.append(f"  #{p.n}: (no comparable photo)")
            continue
        j = int(np.nanargmax(row))
        lines.append(f"  #{p.n} ({p.label}) -> #{photos[j].n}  {'OK' if photos[j].label == p.label else 'WRONG'}")
    return "\n".join(lines)


def fmt(x, pct=False):
    if x is None:
        return "  n/a"
    return f"{x:5.0%}" if pct else f"{x:5.2f}"


# ----------------------------------------------------------------------------- models
class Models:
    """Real models: OWLv2 detector + DINOv2. Replaced by fakes in tests."""

    def detect(self, img, thr):
        return sq.detect(img, thr)

    def _dino(self):
        if "dino" not in sq._models:
            from transformers import AutoModel
            m = AutoModel.from_pretrained(sq.EMBEDDER).to(sq.device()).eval()
            sq._models["dino"] = m
        return sq._models["dino"]

    def patches(self, sq_img):
        import torch
        arr = np.asarray(sq_img.convert("RGB").resize((SIDE, SIDE), Image.BICUBIC), dtype=np.float32) / 255.0
        arr = (arr - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
        x = torch.from_numpy(arr.transpose(2, 0, 1)).float()[None].to(sq.device())
        with torch.no_grad():
            hs = self._dino()(pixel_values=x).last_hidden_state[0, 1:]
        return hs.float().cpu().numpy()

    def embed(self, imgs):
        return sq.embed(imgs, whole=True)


def run(root, models, outdir, thr=0.1):
    root = Path(root)
    dirs = [d for d in sorted(root.iterdir()) if d.is_dir() and sq.list_images([d])]
    if len(dirs) < 2:
        print("Need a folder with at least two subfolders (one per squirrel), each containing photos.")
        return 1
    photos = []
    for d in dirs:
        for f in sq.list_images([d]):
            photos.append(Photo(f, d.name, len(photos) + 1))
    print(f"{len(photos)} photos, {len(dirs)} squirrels: " + ", ".join(
        f"{d.name} (#{min(p.n for p in photos if p.label == d.name)}-#{max(p.n for p in photos if p.label == d.name)})"
        for d in dirs))
    outdir.mkdir(parents=True, exist_ok=True)
    for p in photos:
        prepare(models, p, thr)
        p.emb = models.embed([p.crop])[0]
        p.emb_masked = models.embed([p.fg])[0]
        dbg = p.fg.copy()
        d = ImageDraw.Draw(dbg)
        for part, colr in (("tail", (255, 60, 60)), ("face", (60, 200, 255))):
            if getattr(p, part):
                d.rectangle(getattr(p, part)[0], outline=colr, width=3)
        dbg.thumbnail((480, 480))
        dbg.save(outdir / f"{p.n:02d}_{p.label}.jpg", quality=90)
    print(f"squirrel found in {sum(p.found for p in photos)}/{len(photos)} photos; "
          f"tail found in {sum(p.tail is not None for p in photos)}, face in {sum(p.face is not None for p in photos)}")
    print(f"Cut-outs with tail (red) and face (blue) boxes drawn: {outdir}   <- LOOK AT THESE FIRST\n")

    mats = build_matrices(models, photos)
    labels = [p.label for p in photos]
    G = mats["global"]
    print(f"{'feature':15s} {'top1':>5s} {'AUC':>5s} {'hardAUC':>7s}   photos/pairs used")
    results = {}
    for f in FEATURES:
        r = results[f] = score_matrix(mats[f], labels, G)
        used = f"{r['n_top1']} photos, {r['pairs'][0]} same / {r['pairs'][1]} diff pairs, hard {r['n_hard'][0]}/{r['n_hard'][1]}"
        print(f"{f:15s} {fmt(r['top1'], True)} {fmt(r['auc'])} {fmt(r['hard']):>7s}   {used}")
    print("\nchance: top1 ~50% for two squirrels, AUC 0.50. hardAUC is the pose test: global is expected to be low.")
    print("With this few photos one wrong pair moves a score a lot. Read the pattern, not the decimals.\n")
    for f in ("global", "patch", "patch_tail"):
        print(f"nearest photo by {f}:\n{nearest_table(mats[f], photos)}\n")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", help="folder with one subfolder per squirrel")
    ap.add_argument("--threshold", type=float, default=0.1, help="detector confidence for squirrel/tail/face")
    ap.add_argument("--out", default=str(sq.DATA / "featuretest"))
    args = ap.parse_args()
    sys.exit(run(args.path, Models(), Path(args.out), args.threshold))


if __name__ == "__main__":
    main()
