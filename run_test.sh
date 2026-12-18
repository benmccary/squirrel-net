#!/bin/bash
# Runs the whole matching test on your photos and prints where to look.
# Usage (from your squirrels folder):   bash run_test.sh
# Optional: bash run_test.sh /photos/some_other_folder

PHOTOS="${1:-/photos/homegrown_dataset}"
T="docker compose run --rm -e SQUIRREL_DATA=/data/test1 squirrelid"

echo "=== 1. GPU check ==="
$T check

echo; echo "=== 2. Finding and cropping squirrels in $PHOTOS ==="
$T ingest "$PHOTOS" --threshold 0.1

echo; echo "=== 3. Grouping look-alikes ==="
$T cluster

echo; echo "=== 4. Similarity table ==="
$T compare --center

echo; echo "=== 5. Score (needs one subfolder per squirrel) ==="
$T bench "$PHOTOS" --embedders facebook/dinov2-base --detect --yard 2 --per-id 4

echo
echo "DONE. Now open the pictures in:  data/test1/sheets/"
echo "Each cluster_*.jpg is one group. Two squirrels should end up on two separate sheets."
