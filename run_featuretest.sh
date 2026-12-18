#!/bin/bash
# Tests which features can tell your squirrels apart without just matching their pose.
# Usage (from your squirrels folder):   bash run_featuretest.sh
# Optional: bash run_featuretest.sh /photos/some_other_folder
# The folder needs one subfolder per squirrel.
PHOTOS="${1:-/photos/homegrown_dataset}"
docker compose run --rm -e SQUIRREL_DATA=/data/test1 --entrypoint python3 squirrelid /app/featuretest.py "$PHOTOS"
echo
echo "Now open the cut-out pictures in data/test1/featuretest/ and check the red (tail) and blue (face) boxes."
