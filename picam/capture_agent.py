#!/usr/bin/env python3
"""Minimal squirrel camera agent for Pi 5 + HQ Camera.

Takes photos when motion is detected (PIR sensor or periodic) and sends
them to the desktop for identification. No ML models loaded on the Pi side.

The Pi's only job:
  1. Detect motion (PIR GPIO or timed intervals)
  2. Capture full-res photo with rpicam-still
  3. SCP it to desktop
  4. Sleep until next trigger

All identification happens on the desktop via DINOv2 + FAISS.
"""

import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


# --- Configuration ---
CAPTURE_DIR = str(Path.home() / "squirrelcam" / "outbox")
# Desktop host for sending photos via SSH (rsync destination)
# Replace with your desktop's username and IP address
DESKTOP_HOST = "youruser@desktop-ip"  # e.g., "user@192.168.1.50"
DESKTOP_FOLDER = "/home/benmccary/dev/squirrel-net/photos/inbox"

# Trigger mode: "pir" (PIR sensor on GPIO pin) or "periodic" (every N seconds)
TRIGGER_MODE = "pir"          # "pir" or "periodic"
PIR_PIN = 18                 # BCM pin for PIR sensor
PERIODIC_INTERVAL = 30        # seconds between captures if using periodic mode

# Capture settings
BURST_COUNT = 5                # photos per burst
BURST_DELAY_MS = 300           # ms between burst photos
COOLDOWN_SECONDS = 60          # wait after a capture burst


def ensure_capture_dir():
    os.makedirs(CAPTURE_DIR, exist_ok=True)


def capture_frame(path: Path):
    """Capture a single full-res photo with rpicam-still. Returns True on success."""
    proc = subprocess.run(
        ["rpicam-still", "-o", str(path), "--width", "4032", "--height", "3040"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15
    )
    return proc.returncode == 0


def send_to_desktop(photo_path: str) -> bool:
    """SCP photo to desktop. Returns True on success."""
    try:
        dest = f"{DESKTOP_HOST}:{DESKTOP_FOLDER}/{os.path.basename(photo_path)}"
        subprocess.run(
            ["scp", "-o", "ConnectTimeout=10", photo_path, dest],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30
        )
        return True
    except (subprocess.TimeoutExpired, Exception):
        return False


def capture_burst(count: int, delay_ms: int) -> list[str]:
    """Capture a burst of photos and send each to desktop. Returns list of sent paths."""
    sent = []
    for i in range(count):
        ts = datetime.now(timezone.utc)
        timestamp_str = ts.strftime("%Y%m%d_%H%M%S")
        photo_path = Path(CAPTURE_DIR) / f"squirrel_{timestamp_str}_{i:02d}.jpg"

        if not capture_frame(photo_path):
            print(f"  [{i+1}/{count}] Capture failed, skipping", flush=True)
            continue

        size_kb = photo_path.stat().st_size // 1024
        print(f"  [{i+1}/{count}] Captured {photo_path.name} ({size_kb}KB)", flush=True)

        if send_to_desktop(str(photo_path)):
            print(f"       Sent to desktop ✓", flush=True)
            meta = {
                "timestamp": ts.isoformat(),
                "filename": photo_path.name,
                "size_kb": size_kb,
                "burst_index": i,
                "sent": True,
            }
        else:
            print(f"       Send failed, keeping local copy", flush=True)
            meta = {
                "timestamp": ts.isoformat(),
                "filename": photo_path.name,
                "size_kb": size_kb,
                "burst_index": i,
                "sent": False,
            }

        # Save metadata alongside photo
        meta_path = Path(CAPTURE_DIR) / f"{photo_path.name}.meta.json"
        meta_path.write_text(json.dumps(meta, indent=2))
        sent.append(str(photo_path))

        if delay_ms > 0 and i < count - 1:
            time.sleep(delay_ms / 1000.0)

    return sent


def main():
    ensure_capture_dir()
    print(f"Capture agent starting...", flush=True)
    print(f"  Trigger mode: {TRIGGER_MODE}", flush=True)
    if TRIGGER_MODE == "pir":
        print(f"  PIR pin: GPIO{PIR_PIN} (BCM)", flush=True)
        import RPi.GPIO as GPIO
        GPIO.setmode(GPIO.BCM)
        GPIO.setup(PIR_PIN, GPIO.IN, pull_up_down=GPIO.PUD_DOWN)
    else:
        print(f"  Periodic interval: {PERIODIC_INTERVAL}s", flush=True)

    print(f"  Burst: {BURST_COUNT} photos, cooldown: {COOLDOWN_SECONDS}s", flush=True)
    print("Watching for motion...", flush=True)

    cooldown = 0
    while True:
        cooldown = max(0, cooldown - 1)

        # Wait for trigger
        if TRIGGER_MODE == "pir":
            if cooldown > 0:
                time.sleep(0.5)
                continue
            try:
                GPIO.wait_for_edge(PIR_PIN, GPIO.RISING, timeout=5000)
                if GPIO.input(PIR_PIN):
                    pass  # Motion detected
                else:
                    continue
            except KeyboardInterrupt:
                GPIO.cleanup()
                sys.exit(0)
        elif TRIGGER_MODE == "periodic":
            if cooldown > 0:
                time.sleep(PERIODIC_INTERVAL)
                continue

        print(f"\n[{datetime.now().strftime('%H:%M:%S')}] Motion detected!", flush=True)
        sent = capture_burst(BURST_COUNT, BURST_DELAY_MS)
        if sent:
            print(f"Burst complete: {len(sent)} photos sent", flush=True)
        cooldown = COOLDOWN_SECONDS


if __name__ == "__main__":
    main()
