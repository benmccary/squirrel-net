#!/usr/bin/env python3
"""squirrelid - detect squirrels, crop them, embed the crops, and tell individuals apart.

Pipeline
  ingest    detect squirrels in photos (OWLv2, zero-shot) -> crops + embeddings -> SQLite
  compare   print pairwise similarity between stored crops (quick sanity check)
  cluster   group similar crops into candidate individuals, write contact sheets to review
  label     name a cluster (or specific detection ids)
  identify  match new photos against the labeled squirrels (or report "unknown")
  eval      leave-one-out accuracy on labeled crops

Choosing / testing embedders
  bench     score embedders on a folder-per-individual dataset (see fetch_dataset.py)
  augtest   do stored crops still match their own altered copies better than other squirrels?
  reembed   rebuild stored vectors after switching SQUIRREL_EMBEDDER
  devdata   load a benchmark dataset as stand-in crops, to try the web UI before real photos exist

  check     verify the GPU works inside the container
"""
import argparse
import os
import random
import sqlite3
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps

DATA = Path(os.environ.get("SQUIRREL_DATA", "/data"))
DB_PATH = DATA / "squirrels.db"
CROPS = DATA / "crops"
SHEETS = DATA / "sheets"
OUT = DATA / "identified"
DETECTOR = os.environ.get("SQUIRREL_DETECTOR", "google/owlv2-base-patch16-ensemble")
# A plain Hugging Face id (e.g. facebook/dinov2-base) or a timm model such as
# hf-hub:BVRA/MegaDescriptor-L-384 (MegaDescriptor, trained for individual animal re-ID).
EMBEDDER = os.environ.get("SQUIRREL_EMBEDDER", "facebook/dinov2-base")
LEGACY_EMBEDDER = "facebook/dinov2-base"  # what databases created before the meta table used
QUERY = os.environ.get("SQUIRREL_QUERY", "a photo of a squirrel")
# 1 = pad to a square and resize with no cropping, so the whole animal (tail!) is kept.
WHOLE = os.environ.get("SQUIRREL_WHOLE", "0") == "1"
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

_models = {}


# ----------------------------------------------------------------------------- models
def device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def detector():
    if "det" not in _models:
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
        dev = device()
        proc = Owlv2Processor.from_pretrained(DETECTOR)
        model = Owlv2ForObjectDetection.from_pretrained(DETECTOR).to(dev).eval()
        _models["det"] = (proc, model, dev)
    return _models["det"]


def detect(img, thr):
    """Return [(x1, y1, x2, y2, score)] for squirrels in a PIL image."""
    import torch
    from torchvision.ops import nms
    proc, model, dev = detector()
    inputs = proc(text=[[QUERY]], images=img, return_tensors="pt").to(dev)
    with torch.no_grad():
        out = model(**inputs)
    side = max(img.size)  # OWLv2 pads to a square; boxes come back in padded coordinates
    # The post-processing method was renamed across transformers versions.
    post = (getattr(proc, "post_process_grounded_object_detection", None)
            or getattr(proc, "post_process_object_detection"))
    res = post(out, threshold=thr, target_sizes=torch.tensor([[side, side]], device=dev))[0]
    boxes, scores = res["boxes"].float().cpu(), res["scores"].float().cpu()
    if len(boxes) == 0:
        return []
    keep = nms(boxes, scores, 0.5)
    w, h = img.size
    result = []
    for i in keep.tolist():
        x1, y1, x2, y2 = boxes[i].tolist()
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        if x2 - x1 > 16 and y2 - y1 > 16:
            result.append((x1, y1, x2, y2, float(scores[i])))
    return result


def pad_square(img, fill=(124, 116, 104)):
    """Letterbox to a square so nothing (e.g. the tail) is cropped away."""
    w, h = img.size
    if w == h:
        return img
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), fill)
    canvas.paste(img, ((side - w) // 2, (side - h) // 2))
    return canvas


def embedder_tag():
    """Identifies how stored vectors were made; the database must not mix tags."""
    return EMBEDDER + ("+whole" if WHOLE else "")


def _load_embedder(name):
    """Return fn(list[PIL.Image], whole) -> torch.Tensor (N, D), un-normalised.

    whole=False uses the model's default preprocessing, which centre-crops the image.
    whole=True expects square (padded) images and resizes them without any crop.
    """
    import torch
    dev = device()
    if name.startswith(("hf-hub:", "timm:")):
        import timm
        from torchvision import transforms as T
        model = timm.create_model(name.replace("timm:", "", 1), num_classes=0, pretrained=True)
        model = model.to(dev).eval()
        cfg = timm.data.resolve_data_config({}, model=model)
        default_tf = timm.data.create_transform(**cfg)
        whole_tf = T.Compose([T.Resize(tuple(cfg["input_size"][1:])), T.ToTensor(),
                              T.Normalize(cfg["mean"], cfg["std"])])

        def fn(imgs, whole=False):
            tf = whole_tf if whole else default_tf
            x = torch.stack([tf(im) for im in imgs]).to(dev)
            with torch.no_grad():
                return model(x)
    else:
        from transformers import AutoImageProcessor, AutoModel
        proc = AutoImageProcessor.from_pretrained(name)
        model = AutoModel.from_pretrained(name).to(dev).eval()
        side = (getattr(proc, "crop_size", None) or {}).get("height", 224)

        def fn(imgs, whole=False):
            if whole:
                inputs = proc(images=imgs, return_tensors="pt", do_center_crop=False,
                              size={"shortest_edge": side}).to(dev)
            else:
                inputs = proc(images=imgs, return_tensors="pt").to(dev)
            with torch.no_grad():
                hs = model(**inputs).last_hidden_state
            return torch.cat([hs[:, 0], hs[:, 1:].mean(dim=1)], dim=1)  # CLS + mean patch token
    return fn


def embed(crops, name=None, whole=None):
    """Return L2-normalised embeddings (N, D) for a list of PIL images."""
    import torch
    name = name or EMBEDDER
    whole = WHOLE if whole is None else whole
    key = "emb:" + name
    if key not in _models:
        _models[key] = _load_embedder(name)
    fn = _models[key]
    if whole:
        crops = [pad_square(c) for c in crops]
    out = []
    for i in range(0, len(crops), 16):
        v = torch.nn.functional.normalize(fn(crops[i:i + 16], whole).float(), dim=1)
        out.append(v.cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 1), dtype=np.float32)


def free_embedder(name):
    _models.pop("emb:" + name, None)
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def center(embs):
    """Subtract the mean embedding and re-normalise.

    Raw embeddings share a large common component, so everything looks ~0.85 similar.
    Removing it leaves the differences that actually separate individuals.
    """
    c = embs - embs.mean(axis=0, keepdims=True)
    return c / np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-8)


def crop_with_margin(img, box, margin=0.05):
    x1, y1, x2, y2 = box
    mx, my = (x2 - x1) * margin, (y2 - y1) * margin
    return img.crop((max(0, x1 - mx), max(0, y1 - my),
                     min(img.width, x2 + mx), min(img.height, y2 + my)))


# ----------------------------------------------------------------------------- storage
def db():
    DATA.mkdir(parents=True, exist_ok=True)
    # check_same_thread=False: the web server may open a connection in one worker thread and use it in
    # another. Each connection serves one request at a time, so this is safe.
    con = sqlite3.connect(DB_PATH, timeout=10, check_same_thread=False)
    con.execute("PRAGMA busy_timeout=10000")
    con.execute("PRAGMA journal_mode=WAL")  # lets the web UI and the CLI use the database together
    con.executescript("""
        CREATE TABLE IF NOT EXISTS processed(src TEXT PRIMARY KEY);
        CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
        CREATE TABLE IF NOT EXISTS personas(name TEXT PRIMARY KEY, text TEXT, updated REAL);
        CREATE TABLE IF NOT EXISTS detections(
            id INTEGER PRIMARY KEY, src TEXT, crop TEXT,
            x1 REAL, y1 REAL, x2 REAL, y2 REAL, score REAL, taken REAL,
            emb BLOB, cluster INTEGER, name TEXT);
    """)
    if "rejected" not in {r[1] for r in con.execute("PRAGMA table_info(detections)")}:
        con.execute("ALTER TABLE detections ADD COLUMN rejected INTEGER DEFAULT 0")  # "not a squirrel"
        con.commit()
    return con


def check_embedder(con):
    """Refuse to mix vectors made with different embedders / preprocessing in one database."""
    tag = embedder_tag()
    row = con.execute("SELECT value FROM meta WHERE key='embedder'").fetchone()
    n = con.execute("SELECT COUNT(*) FROM detections").fetchone()[0]
    if n == 0 or row is None:
        stored = tag if n == 0 else LEGACY_EMBEDDER
        con.execute("INSERT OR REPLACE INTO meta VALUES('embedder', ?)", (stored,))
        con.commit()
    else:
        stored = row[0]
    if stored != tag:
        sys.exit(f"The database was built with {stored!r} but the current setting is {tag!r} "
                 "(SQUIRREL_EMBEDDER / SQUIRREL_WHOLE).\n"
                 "Run `reembed` to rebuild the stored vectors with the current setting, "
                 "or set them back.")


def load_all(con, only_labeled=False):
    q = "SELECT id, crop, emb, cluster, name, taken FROM detections WHERE COALESCE(rejected,0)=0"
    if only_labeled:
        q += " AND name IS NOT NULL"
    rows = con.execute(q + " ORDER BY id").fetchall()
    ids = [r[0] for r in rows]
    crops = [r[1] for r in rows]
    embs = np.stack([np.frombuffer(r[2], dtype=np.float32) for r in rows]) if rows else np.zeros((0, 1))
    return ids, crops, embs, [r[3] for r in rows], [r[4] for r in rows], [r[5] for r in rows]


def list_images(paths):
    files = []
    for p in map(Path, paths):
        if p.is_dir():
            files += [f for f in sorted(p.rglob("*")) if f.suffix.lower() in IMG_EXT]
        elif p.suffix.lower() in IMG_EXT:
            files.append(p)
    return files


def open_image(path):
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")


# ----------------------------------------------------------------------------- commands
def cmd_check(_):
    import torch
    print("torch", torch.__version__, "| hip", getattr(torch.version, "hip", None))
    if not torch.cuda.is_available():
        print("GPU NOT available -> everything would run on CPU. See README troubleshooting.")
        return 1
    props = torch.cuda.get_device_properties(0)
    print("device:", torch.cuda.get_device_name(0), getattr(props, "gcnArchName", ""))
    a = torch.randn(1024, 1024, device="cuda", dtype=torch.float16)
    b = torch.randn(1024, 1024, device="cuda", dtype=torch.float16)
    gpu = (a @ b).float().cpu()
    cpu = (a.cpu().float() @ b.cpu().float())
    err = (gpu - cpu).abs().max().item()
    print(f"matmul max abs diff vs CPU: {err:.3f} ({'OK' if err < 2.0 else 'SUSPICIOUS'})")
    return 0


def cmd_ingest(args):
    con = db()
    check_embedder(con)
    CROPS.mkdir(parents=True, exist_ok=True)
    done = {r[0] for r in con.execute("SELECT src FROM processed")}
    files = [f for f in list_images(args.paths) if str(f) not in done]
    print(f"{len(files)} new image(s)")
    from tqdm import tqdm
    n_det = 0
    for f in tqdm(files):
        try:
            img = open_image(f)
        except Exception as e:  # corrupt/partial files from the camera happen
            print(f"skip {f}: {e}")
            continue
        boxes = detect(img, args.threshold)
        if boxes:
            crops = [crop_with_margin(img, b[:4]) for b in boxes]
            embs = embed(crops)
            taken = f.stat().st_mtime
            for (x1, y1, x2, y2, s), crop, e in zip(boxes, crops, embs):
                cur = con.execute(
                    "INSERT INTO detections(src,x1,y1,x2,y2,score,taken,emb) VALUES (?,?,?,?,?,?,?,?)",
                    (str(f), x1, y1, x2, y2, s, taken, e.astype(np.float32).tobytes()))
                path = CROPS / f"{cur.lastrowid:06d}.jpg"
                crop.save(path, quality=92)
                con.execute("UPDATE detections SET crop=? WHERE id=?", (str(path), cur.lastrowid))
                n_det += 1
        con.execute("INSERT OR IGNORE INTO processed(src) VALUES (?)", (str(f),))
        con.commit()
    print(f"stored {n_det} squirrel crop(s). Total: "
          f"{con.execute('SELECT COUNT(*) FROM detections').fetchone()[0]}")


def cmd_reembed(_):
    con = db()
    rows = con.execute("SELECT id, crop FROM detections ORDER BY id").fetchall()
    print(f"re-embedding {len(rows)} crop(s) with {embedder_tag()}")
    from tqdm import tqdm
    for i in tqdm(range(0, len(rows), 32)):
        batch = rows[i:i + 32]
        imgs = [Image.open(p).convert("RGB") for _, p in batch]
        embs = embed(imgs)
        con.executemany("UPDATE detections SET emb=? WHERE id=?",
                        [(e.astype(np.float32).tobytes(), r[0]) for e, r in zip(embs, batch)])
    con.execute("UPDATE detections SET cluster=NULL")  # old clusters came from the old vectors
    con.execute("INSERT OR REPLACE INTO meta VALUES('embedder', ?)", (embedder_tag(),))
    con.commit()
    print("done. Run `cluster` again; existing labels were kept.")


def cmd_compare(args):
    con = db()
    check_embedder(con)
    rows = con.execute("SELECT id, src, emb, name FROM detections "
                       "WHERE COALESCE(rejected,0)=0 ORDER BY id").fetchall()
    if len(rows) < 2:
        print("Need at least 2 crops. Run ingest first.")
        return 1
    ids = [r[0] for r in rows]
    srcs = [Path(r[1]).name for r in rows]
    names = [r[3] for r in rows]
    embs = np.stack([np.frombuffer(r[2], dtype=np.float32) for r in rows])
    if args.center:
        embs = center(embs)
        print("(embeddings centered: shared component removed)")
    sims = embs @ embs.T
    n = len(ids)
    print("Crops (id -> source file):")
    for i in range(n):
        print(f"  #{ids[i]:<5d} {srcs[i]}" + (f"   [{names[i]}]" if names[i] else ""))
    if n <= args.matrix_max:
        print("\nSimilarity matrix (1.00 = identical):")
        print("        " + "".join(f"#{i:<6d}" for i in ids))
        for a in range(n):
            print(f"#{ids[a]:<6d}" + "".join(f"{sims[a, b]:<7.2f}" for b in range(n)))
    print(f"\nClosest matches for each crop (top {args.top}):")
    for a in range(n):
        order = [b for b in np.argsort(-sims[a]) if b != a][:args.top]
        txt = ", ".join(f"#{ids[b]} ({srcs[b]}) {sims[a, b]:.2f}" for b in order)
        print(f"  #{ids[a]} ({srcs[a]}): {txt}")
    off = sims[~np.eye(n, dtype=bool)]
    print(f"\nAll pairs: min {off.min():.2f}  median {np.median(off):.2f}  max {off.max():.2f}")
    print("Good sign: crops of the same squirrel score clearly higher than crops of different squirrels.")


def contact_sheet(paths, labels, thumb=160, cols=6):
    rows = (len(paths) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * thumb, rows * (thumb + 14)), "white")
    d = ImageDraw.Draw(sheet)
    for i, (p, lab) in enumerate(zip(paths, labels)):
        im = ImageOps.contain(Image.open(p).convert("RGB"), (thumb, thumb))
        x, y = (i % cols) * thumb, (i // cols) * (thumb + 14)
        sheet.paste(im, (x, y))
        d.text((x + 2, y + thumb), lab, fill="black")
    return sheet


def cmd_cluster(args):
    from sklearn.cluster import AgglomerativeClustering
    con = db()
    check_embedder(con)
    ids, crops, embs, _, names, _ = load_all(con)
    if len(ids) < 2:
        print("Need at least 2 detections. Run ingest first.")
        return 1
    use_center = args.center == "yes" or (args.center == "auto" and len(ids) >= 20)
    X = center(embs) if use_center else embs
    d = 1 - X @ X.T
    np.fill_diagonal(d, np.inf)
    print(f"centering: {'on' if use_center else 'off'} | median nearest-neighbour distance "
          f"{np.median(d.min(axis=1)):.3f} (cluster --distance should usually be a bit above this)")
    labels = AgglomerativeClustering(
        n_clusters=None, distance_threshold=args.distance,
        metric="cosine", linkage="average").fit_predict(X)
    con.executemany("UPDATE detections SET cluster=? WHERE id=?",
                    [(int(c), i) for c, i in zip(labels, ids)])
    con.commit()
    SHEETS.mkdir(parents=True, exist_ok=True)
    for old in SHEETS.glob("cluster_*.jpg"):
        old.unlink()
    order = sorted(set(labels), key=lambda c: -(labels == c).sum())
    print(f"{len(order)} candidate individuals from {len(ids)} crops (distance<{args.distance})")
    for c in order:
        idx = [k for k, l in enumerate(labels) if l == c][:args.max_per_sheet]
        sheet = contact_sheet([crops[k] for k in idx],
                              [f"#{ids[k]}" + (f" {names[k]}" if names[k] else "") for k in idx])
        sheet.save(SHEETS / f"cluster_{c:03d}.jpg", quality=88)
        print(f"  cluster {c:3d}: {(labels == c).sum():4d} crops")
    print(f"Review contact sheets in {SHEETS}, then: label --cluster N --name NAME")


def cmd_label(args):
    con = db()
    if args.cluster is not None:
        cur = con.execute("UPDATE detections SET name=? WHERE cluster=?", (args.name, args.cluster))
    elif args.ids:
        cur = con.executemany("UPDATE detections SET name=? WHERE id=?",
                              [(args.name, i) for i in args.ids])
    else:
        print("Give --cluster N or --ids ...")
        return 1
    con.commit()
    print(f"labeled {cur.rowcount} crop(s) as {args.name!r}")


def auto_threshold(gal, names):
    """Midpoint between mean same-squirrel and mean different-squirrel similarity."""
    names = np.array(names)
    sims = gal @ gal.T
    same = names[:, None] == names[None, :]
    off = ~np.eye(len(names), dtype=bool)
    pos, neg = sims[same & off], sims[~same]
    if len(pos) == 0 or len(neg) == 0:
        return None
    return float((pos.mean() + neg.mean()) / 2)


def cmd_identify(args):
    con = db()
    check_embedder(con)
    _, _, gal, _, names, _ = load_all(con, only_labeled=True)
    if len(gal) == 0:
        print("No labeled squirrels yet. Run cluster + label first.")
        return 1
    thr = args.min_sim
    if thr is None:
        thr = auto_threshold(gal, names)
        if thr is None:
            thr = 0.6
            print("Not enough labeled data to pick a threshold (need >=2 squirrels, one with >=2 crops); "
                  "using 0.6, which is probably wrong. Treat results with caution.")
        else:
            print(f"match threshold {thr:.3f} (midpoint of same- vs different-squirrel similarity "
                  "in your labeled crops; override with --min-sim)")
    OUT.mkdir(parents=True, exist_ok=True)
    uniq = sorted(set(names))
    names_arr = np.array(names)
    for f in list_images(args.paths):
        img = open_image(f)
        boxes = detect(img, args.threshold)
        if not boxes:
            print(f"{f.name}: no squirrel found")
            continue
        embs = embed([crop_with_margin(img, b[:4]) for b in boxes])
        draw = ImageDraw.Draw(img)
        for b, e in zip(boxes, embs):
            sims = gal @ e
            per = {n: float(np.sort(sims[names_arr == n])[::-1][:3].mean()) for n in uniq}  # mean of top-3
            best = max(per, key=per.get)
            verdict = best if per[best] >= thr else "unknown/new"
            ranked = ", ".join(f"{n}={s:.2f}" for n, s in sorted(per.items(), key=lambda kv: -kv[1])[:3])
            print(f"{f.name}: {verdict}  (det score {b[4]:.2f}; {ranked})")
            draw.rectangle(b[:4], outline="red", width=4)
            draw.text((b[0] + 6, b[1] + 6), f"{verdict} {per[best]:.2f}", fill="yellow")
        img.save(OUT / f.name)


def cmd_eval(_):
    con = db()
    check_embedder(con)
    ids, _, embs, _, names, taken = load_all(con, only_labeled=True)
    if len(set(names)) < 2:
        print("Need at least 2 labeled squirrels.")
        return 1
    names = np.array(names)
    taken = np.array(taken)
    sims = embs @ embs.T
    correct = total = 0
    for i in range(len(ids)):
        mask = np.abs(taken - taken[i]) > 300  # ignore shots within 5 min (same burst/visit)
        mask[i] = False
        if not mask.any() or not (names[mask] == names[i]).any():
            continue
        j = np.argmax(np.where(mask, sims[i], -1))
        correct += int(names[j] == names[i])
        total += 1
    print(f"1-NN accuracy (excluding same-visit shots): {correct}/{total} = {correct / max(total, 1):.1%}")
    print("Note: labels came from clustering the same embeddings, so this is optimistic until you "
          "correct clusters by hand or label from video/known sequences.")


# ----------------------------------------------------------------------------- embedder testing
def retrieval_metrics(embs, labels):
    """Leave-one-out retrieval + same/different similarity statistics."""
    from sklearn.metrics import roc_auc_score
    labels = np.asarray(labels)
    n = len(labels)
    sims = embs @ embs.T
    masked = sims.copy()
    np.fill_diagonal(masked, -np.inf)
    order = np.argsort(-masked, axis=1)[:, :5]
    top1 = float(np.mean(labels[order[:, 0]] == labels))
    top5 = float(np.mean([(labels[order[i]] == labels[i]).any() for i in range(n)]))
    iu = np.triu_indices(n, 1)
    s = sims[iu]
    same = (labels[:, None] == labels[None, :])[iu]
    return dict(top1=top1, top5=top5, same=float(s[same].mean()), diff=float(s[~same].mean()),
                auc=float(roc_auc_score(same, s)))


def yard_top1(embs, labels, n_ids, trials, seed=0):
    """Average top-1 when only n_ids random individuals are present (a small yard)."""
    labels = np.asarray(labels)
    uniq = np.unique(labels)
    if len(uniq) < n_ids:
        return None
    rng = np.random.default_rng(seed)  # same draws for every row, so rows compare fairly
    scores = []
    for _ in range(trials):
        pick = rng.choice(uniq, size=n_ids, replace=False)
        idx = np.where(np.isin(labels, pick))[0]
        sims = embs[idx] @ embs[idx].T
        np.fill_diagonal(sims, -np.inf)
        scores.append(float(np.mean(labels[idx][np.argmax(sims, axis=1)] == labels[idx])))
    return float(np.mean(scores))


def cmd_bench(args):
    root = Path(args.path)
    items = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        files = list_images([d])[:args.per_id]
        if len(files) >= 2:
            items += [(f, d.name) for f in files]
    labels = [lab for _, lab in items]
    n_id = len(set(labels))
    if n_id < 2:
        print(f"Expected {root}/<individual>/<images>, with at least 2 individuals of >=2 images each.")
        return 1
    print(f"{len(items)} images, {n_id} individuals (<= {args.per_id} images each)")
    from tqdm import tqdm
    rows = []
    modes = [m.strip() for m in args.preproc.split(",") if m.strip()]
    for name in [m.strip() for m in args.embedders.split(",") if m.strip()]:
        for mode in modes:
            print(f"\nembedding with {name} [{mode}]")
            vecs = []
            for i in tqdm(range(0, len(items), 32)):
                imgs = []
                for f, _ in items[i:i + 32]:
                    img = open_image(f)
                    if args.detect:
                        boxes = detect(img, 0.2)
                        if boxes:
                            img = crop_with_margin(img, max(boxes, key=lambda b: b[4])[:4])
                    imgs.append(img)
                vecs.append(embed(imgs, name, whole=(mode == "whole")))
            embs = np.concatenate(vecs)
            for tag, e in (("raw", embs), ("centered", center(embs))):
                m = retrieval_metrics(e, labels)
                m["yard"] = yard_top1(e, labels, args.yard, args.trials)
                rows.append((f"{name} [{mode}, {tag}]", m))
        free_embedder(name)
    yh = f"yard{args.yard}"
    print(f"\n{'embedder':<58}{'top1':>7}{'top5':>7}{'same':>7}{'diff':>7}{'AUC':>7}{yh:>8}")
    for name, m in rows:
        y = f"{m['yard']:.1%}" if m["yard"] is not None else "n/a"
        print(f"{name:<58}{m['top1']:>7.1%}{m['top5']:>7.1%}{m['same']:>7.2f}{m['diff']:>7.2f}"
              f"{m['auc']:>7.3f}{y:>8}")
    print(f"\ntop1/top5: how often the nearest image(s) show the same individual (higher is better).\n"
          "same/diff: average similarity of same- vs different-individual pairs; you want a wide gap.\n"
          "AUC: 1.0 = perfect separation, 0.5 = chance.\n"
          f"{yh}: top1 when only {args.yard} random individuals are present, like a small yard "
          f"(average of {args.trials} draws; chance is roughly {1 / args.yard:.0%}).\n"
          "[crop] = the model's default preprocessing (centre-crops); [whole] = pad to square, no crop.\n"
          "Near-duplicate frames of one animal flatter every score.")


def augment(img, rng):
    w, h = img.size
    s = rng.uniform(0.8, 1.0)
    cw, ch = max(16, int(w * s)), max(16, int(h * s))
    x0, y0 = rng.randint(0, w - cw), rng.randint(0, h - ch)
    im = img.crop((x0, y0, x0 + cw, y0 + ch))
    im = ImageEnhance.Brightness(im).enhance(rng.uniform(0.7, 1.3))
    im = ImageEnhance.Contrast(im).enhance(rng.uniform(0.8, 1.2))
    if rng.random() < 0.5:
        im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0.5, 1.5)))
    return im  # no flips: a mirrored squirrel has its markings on the wrong side


def cmd_augtest(args):
    con = db()
    check_embedder(con)
    ids, crops, embs, _, _, _ = load_all(con)
    if len(ids) < 2:
        print("Need at least 2 crops. Run ingest first.")
        return 1
    rng = random.Random(0)
    aug_imgs, owner = [], []
    for k, p in enumerate(crops):
        img = Image.open(p).convert("RGB")
        for _ in range(args.copies):
            aug_imgs.append(augment(img, rng))
            owner.append(k)
    aug = embed(aug_imgs)
    owner = np.array(owner)
    sims = embs @ aug.T                      # (crops, augmented copies)
    own = np.array([sims[k, owner == k].mean() for k in range(len(ids))])
    other = np.array([sims[k, owner != k].mean() for k in range(len(ids))])
    nearest = np.argmax(sims, axis=0)        # for each augmented copy, nearest original crop
    acc = float(np.mean(nearest == owner))
    print(f"{len(ids)} crops x {args.copies} altered copies (crop/brightness/contrast/blur)")
    print(f"similarity to its OWN altered copies:   {own.mean():.3f}")
    print(f"similarity to OTHER crops' copies:      {other.mean():.3f}")
    print(f"altered copy matched back to its source: {acc:.0%}")
    print("This only tests robustness to image changes, not to a squirrel changing pose or lighting.")


DEMO_NAMES = ["Bandit", "Duchess", "Chunk", "Pickles", "Nutmeg", "Waffles", "Gizmo", "Pearl"]
DEMO_PERSONAS = {
    "Bandit": "Self-appointed feeder boss. Dramatic, entitled, convinced every peanut is rightfully hers. Never apologizes.",
    "Duchess": "Glamorous and fashionably late. Hates being ignored and will vanish for days just to make a point.",
    "Chunk": "Sweet but oblivious. Chronically hungry, loyal to anyone who shares, cries easily.",
    "Pickles": "Paranoid conspiracy theorist. Is convinced the feeder is being watched. (It is.)",
    "Nutmeg": "Quiet overachiever who secretly keeps score of everyone's visits.",
}


def cmd_devdata(args):
    """Load a folder-per-individual dataset as stand-in crops, with a made-up week of visits, so the web UI
    and the story writer can be tried without real photos."""
    if not DATA.name.startswith("dev") and not args.force:
        sys.exit(f"Refusing to write stand-in data into {DATA}. Use a separate folder, e.g.\n"
                 "  docker compose run --rm -e SQUIRREL_DATA=/data/dev squirrelid devdata /data/bench/<dataset>\n"
                 "and start the UI on it with UI_DATA=/data/dev in .env. (--force overrides this check.)")
    import time
    from tqdm import tqdm
    con = db()
    check_embedder(con)
    CROPS.mkdir(parents=True, exist_ok=True)
    if args.reset:
        for table in ("detections", "personas", "processed"):
            con.execute(f"DELETE FROM {table}")
        con.execute("DROP TABLE IF EXISTS stories")
        con.commit()
        for f in CROPS.glob("*.jpg"):
            f.unlink()
    rng = random.Random(0)
    dirs = sorted(p for p in Path(args.path).iterdir() if p.is_dir())
    rng.shuffle(dirs)
    dirs = dirs[:args.n_ids]

    # one embedding + thumbnail per source photo; every fake "frame" reuses them
    pool = []
    for d in tqdm(dirs, desc="embedding"):
        files = list_images([d])[:args.per_id]
        imgs = [open_image(f) for f in files]
        pool.append((files, imgs, embed(imgs)))

    now = time.time()
    lt = time.localtime(now)
    midnight = time.mktime((lt.tm_year, lt.tm_mon, lt.tm_mday, 0, 0, 0, 0, 0, -1))
    habit_hours = [7.5, 12.5, 17.0, 9.0, 15.0, 8.0, 18.5, 11.0]

    def place(off, hour):
        """Start time for a visit `off` days ago; today's visits are always safely in the past."""
        t = midnight - off * 86400 + hour * 3600 + rng.uniform(-1200, 1200)
        if off == 0 and t > now - 2400:
            t = max(midnight + 60, now - rng.uniform(2700, 4 * 3600))
        return t

    def frames(start):
        n = rng.randint(2, 4)
        return [start + sum(rng.uniform(3, 6) for _ in range(k)) for k in range(n)]

    schedule = []    # (individual index, [frame times])
    bandit_first = {}
    for off in range(args.days - 1, -1, -1):
        for i in range(len(dirs)):
            named = i < args.label_first
            if i == 1 and args.days >= 5 and 1 <= off <= 3:
                continue                                    # Duchess vanishes for three days to make a point
            if i != 0 and rng.random() > (0.85 if named else 0.5):
                continue
            for k in range(2 if i == 0 else rng.randint(1, 2)):
                hour = habit_hours[i % 8] + k * 4.5
                if i == 2 and k == 0 and off in bandit_first and off % 2 == 0:
                    start = bandit_first[off] + rng.uniform(40, 90)       # arrives right after Bandit leaves
                elif i == 2 and k == 0 and off == 1 and off in bandit_first:
                    start = bandit_first[off] + rng.uniform(2, 8)         # shows up while Bandit is still there
                else:
                    start = place(off, hour)
                ft = frames(start)
                if i == 0 and k == 0:
                    bandit_first[off] = ft[-1]
                schedule.append((i, ft))
    schedule.sort(key=lambda v: v[1][0])

    n = 0
    for i, ft in schedule:
        files, imgs, embs = pool[i]
        name = None
        if i < args.label_first:
            name = DEMO_NAMES[i] if i < len(DEMO_NAMES) else f"{DEMO_NAMES[i % len(DEMO_NAMES)]} {i}"
        for j, t in enumerate(ft):
            k = (j + int(t)) % len(files)
            cur = con.execute(
                "INSERT INTO detections(src,x1,y1,x2,y2,score,taken,emb,name) VALUES (?,?,?,?,?,?,?,?,?)",
                (str(files[k]), 0, 0, imgs[k].width, imgs[k].height, 1.0, t,
                 embs[k].astype(np.float32).tobytes(), name))
            path = CROPS / f"{cur.lastrowid:06d}.jpg"
            ImageOps.contain(imgs[k], (512, 512)).save(path, quality=90)
            con.execute("UPDATE detections SET crop=? WHERE id=?", (str(path), cur.lastrowid))
            n += 1
    for i in range(min(args.label_first, len(dirs))):
        nm = DEMO_NAMES[i] if i < len(DEMO_NAMES) else f"{DEMO_NAMES[i % len(DEMO_NAMES)]} {i}"
        con.execute("INSERT OR REPLACE INTO personas(name, text, updated) VALUES (?,?,?)",
                    (nm, DEMO_PERSONAS.get(nm, "Mysterious. Mostly just here for the snacks."), now))
    con.commit()
    print(f"loaded {n} stand-in frames in {len(schedule)} visits over {args.days} days into {DB_PATH}.\n"
          f"{min(args.label_first, len(dirs))} squirrels are named (with personalities); the rest show up as "
          "unidentified visitors until you name them in the web UI.")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check").set_defaults(fn=cmd_check)
    s = sub.add_parser("ingest")
    s.add_argument("paths", nargs="+")
    s.add_argument("--threshold", type=float, default=0.2, help="detector confidence")
    s.set_defaults(fn=cmd_ingest)
    sub.add_parser("reembed").set_defaults(fn=cmd_reembed)
    s = sub.add_parser("compare")
    s.add_argument("--top", type=int, default=3)
    s.add_argument("--matrix-max", type=int, default=15, help="print full matrix up to this many crops")
    s.add_argument("--center", action="store_true", help="remove the shared component before comparing")
    s.set_defaults(fn=cmd_compare)
    s = sub.add_parser("cluster")
    s.add_argument("--distance", type=float, default=0.35, help="cosine distance cut; lower = more clusters")
    s.add_argument("--max-per-sheet", type=int, default=48)
    s.add_argument("--center", choices=["auto", "yes", "no"], default="auto",
                   help="auto = center when there are >= 20 crops")
    s.set_defaults(fn=cmd_cluster)
    s = sub.add_parser("label")
    s.add_argument("--cluster", type=int)
    s.add_argument("--ids", type=int, nargs="+")
    s.add_argument("--name", required=True)
    s.set_defaults(fn=cmd_label)
    s = sub.add_parser("identify")
    s.add_argument("paths", nargs="+")
    s.add_argument("--threshold", type=float, default=0.2)
    s.add_argument("--min-sim", type=float, default=None,
                   help="below this -> unknown/new squirrel (default: chosen from your labeled crops)")
    s.set_defaults(fn=cmd_identify)
    sub.add_parser("eval").set_defaults(fn=cmd_eval)
    s = sub.add_parser("bench")
    s.add_argument("path", help="folder with one subfolder of images per individual")
    s.add_argument("--embedders", default="facebook/dinov2-base,hf-hub:BVRA/MegaDescriptor-L-384",
                   help="comma-separated list to compare")
    s.add_argument("--per-id", type=int, default=20, help="max images per individual")
    s.add_argument("--detect", action="store_true", help="crop to the detected squirrel first")
    s.add_argument("--preproc", default="crop,whole",
                   help="comma-separated: crop (model default) and/or whole (pad to square, no crop)")
    s.add_argument("--yard", type=int, default=8, help="size of the simulated yard population")
    s.add_argument("--trials", type=int, default=200, help="random yards to average over")
    s.set_defaults(fn=cmd_bench)
    s = sub.add_parser("devdata")
    s.add_argument("path", help="folder-per-individual dataset, e.g. /data/bench/SpottedHyenaID109")
    s.add_argument("--n-ids", type=int, default=8, help="how many individuals to load")
    s.add_argument("--per-id", type=int, default=6, help="photos per individual to use")
    s.add_argument("--days", type=int, default=7, help="length of the made-up history")
    s.add_argument("--label-first", type=int, default=3,
                   help="how many individuals to pre-name (with personalities); the rest stay unidentified")
    s.add_argument("--reset", action="store_true", help="wipe the stand-in database first")
    s.add_argument("--force", action="store_true")
    s.set_defaults(fn=cmd_devdata)
    s = sub.add_parser("augtest")
    s.add_argument("--copies", type=int, default=3)
    s.set_defaults(fn=cmd_augtest)
    args = p.parse_args()
    sys.exit(args.fn(args) or 0)


if __name__ == "__main__":
    main()
