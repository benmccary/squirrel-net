#!/bin/bash
# Tries a pretrained animal pose model on your photos (a throwaway container: nothing is installed permanently).
# Usage (from your squirrels folder):   bash run_posetest.sh
# Optional: bash run_posetest.sh /photos/some_other_folder
PHOTOS="${1:-/photos/homegrown_dataset}"
docker compose run --rm -e SQUIRREL_DATA=/data/test1 -e HF_HUB_OFFLINE=0 --entrypoint bash squirrelid -c "
  python3 -m pip install --no-cache-dir -c /tmp/torch-constraints.txt deeplabcut \
  && python3 /app/posetest.py '$PHOTOS'"
echo
echo "Now open the pictures in data/test1/posetest/labeled/ and check where the dots landed."
