#!/usr/bin/env bash
# Quick script to run the YOLO filter once on photos in inbox/
set -euo pipefail
cd "$(dirname "$0")"
python3 classify_squirrels.py
