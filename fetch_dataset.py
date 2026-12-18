#!/usr/bin/env python3
"""Download a public animal re-ID dataset and export it as folder-per-individual for `squirrelid.py bench`.

Usage (inside the container):
  python3 /app/fetch_dataset.py SpottedHyenaID109
  python3 /app/fetch_dataset.py LeopardID102 --per-id 15

Output: /data/bench/<DatasetName>/<individual>/<image files>
Needs internet. Keep HF_HUB_OFFLINE=0 while downloading.
"""
import argparse
import os
import shutil
import sys
from pathlib import Path

DATA = Path(os.environ.get("SQUIRREL_DATA", "/data"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name", help="dataset class name from wildlife_datasets, e.g. SpottedHyenaID109")
    ap.add_argument("--per-id", type=int, default=20, help="max images copied per individual")
    ap.add_argument("--min-images", type=int, default=3, help="skip individuals with fewer images")
    args = ap.parse_args()

    from wildlife_datasets import datasets
    cls = getattr(datasets, args.name, None)
    if cls is None:
        sys.exit(f"Unknown dataset {args.name!r}. See the dataset list in the wildlife-datasets docs.")

    raw = DATA / "bench_raw" / args.name
    if not raw.exists() or not any(raw.iterdir()):
        print(f"downloading {args.name} -> {raw}")
        raw.mkdir(parents=True, exist_ok=True)
        cls.get_data(str(raw))
    else:
        print(f"using existing download in {raw}")

    ds = cls(str(raw))
    df = ds.df
    root = Path(ds.root)
    out = DATA / "bench" / args.name
    if out.exists():
        shutil.rmtree(out)

    n_ids = n_imgs = 0
    for ident, grp in df.groupby("identity"):
        if len(grp) < args.min_images:
            continue
        dest = out / str(ident).replace("/", "_")
        dest.mkdir(parents=True, exist_ok=True)
        for k, rel in enumerate(grp["path"].tolist()[:args.per_id]):
            src = root / rel
            if not src.exists():
                continue
            shutil.copy(src, dest / f"{k:03d}_{src.name}")
            n_imgs += 1
        n_ids += 1
    print(f"exported {n_imgs} images of {n_ids} individuals to {out}")
    print(f"next: docker compose run --rm squirrelid bench /data/bench/{args.name}")


if __name__ == "__main__":
    main()
