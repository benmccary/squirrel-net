# Squirrel ID System Architecture

Pi camera trap → Framework Desktop inference pipeline. Inference always runs on the host; Pi handles capture + detection triggering.

## System overview

```
┌──────────────────────────────────────┐   ┌──────────────────────────────────────┐
│          Raspberry Pi 5              │   │   Framework Desktop (your machine)    │
│                                      │   │                                       │
│  📷 Camera (CSI/USB)                 │   │   Existing code (squirrelid.py)       │
│      ↓                               │   │   Docker / ROCm GPU                   │
│  Power management                   │   │                                       │
│  sleep (1 Hz tick) ────────────────►│   │   ingest /photos → DB + crops         │
│                                      │   │   identify → returns name               │
│  PIR motion sensor                  │   │   eval / bench / cluster                │
│      ↓                               │   │   Web UI at :8080                     │
│  YOLOv8n (squirrel/animal)           │   │                                       │
│  "squirrel present?"                 │   │   Stories → Telegram/Discord            │
│      ↓                             jpg│   │                                       │
│  Crop ROI, resize to ~800px           │   │                                       │
│      ↓                               │   │                                       │
│  HTTP POST → host:9090/ingest        │   │                                       │
│                                      │   │                                       │
│  Wait for response:                   │   │                                       │
│  {                                    │   │                                       │
│    "name": "Bandit",                  │   │                                       │
│    "confidence": 0.87,                │   │                                       │
│    "new_squirrel": false               │   │                                       │
│  }                                     │   │                                       │
│                                      │   │                                       │
│  LED blink (ID flash)                  │   │                                       │
└──────────────────────────────────────┘   └──────────────────────────────────────┘
```

## Pi side — what runs on the Pi

### Power budget (approximate)
| State | Draw | Notes |
|---|---|---|
| Deep sleep (PIR waiting) | ~0.5 W | Pi 5 off, GPIO interrupt wakes it |
| Frame diff loop running | ~1-2 W | Pure Python cv2 frame subtraction |
| YOLO inference (on) | ~4-5 W | PPYOLOe-nano on NNAPI/CVX runs briefly |
| Capture + upload | ~3-4 W | Camera active, network tx, brief spike |
| Idle wake (nothing found) | ~1 W | Back to sleep in <1s |

Net: ~0.5W average. Solar panel or USB wall adapter works.

### Pi Python — `squirrel_cam.py` (~200 lines)

```python
# Core loop
while True:
    frame = cam.read()
    # Low-power motion check: frame difference every second
    if motion_detected(frame):
        # Wake YOLO every 5 seconds for confirmation
        if yolo.detect(frame, classes=["squirrel", "fox", "cat"]) > threshold:
            # It's a squirrel (or animal) — capture burst
            photos = cam.burst(3, interval=0.1)
            # Crop to bbox + margin, resize longest edge to 800px
            crop = [resized(p, bboxes[i]) for p, bboxes in zip(photos)]
            # Send to host
    response = http.post(f"{HOST}/ingest", json={"photos": crops, "ts": now()})

    # Feedback: LED blink count = squirrel ID number
    blink_led(response["name"], count=response["blink_count"])
```

### Key design decisions for the Pi:
1. **YOLOv8n on Pi** — YOLOv8 nano (~3MB) runs decently via `ultralytics` + NNAPI/NPU delegate. Train on ~500 labeled frames from your yard (or use a pre-trained wildlife model). Classes: squirrel, fox, cat, bird, empty — filter non-squirrels.
2. **Frame diff as wake gate** — Don't run YOLO continuously. Frame difference (pure numpy) at ~1 Hz is trivial on a Pi 5. Only when motion exceeds threshold do you wake YOLO.
3. **Crop + resize before upload** — Full-res camera images are 12+ MB. Crop to detected ROI and resize to 800px saves bandwidth and host inference time.
4. **Local classification fallback (optional)** — MobileViT or EdgeNeXt distilled from DINOv2 embeddings for instant on-Pi identification. Phase 3.

## Host side — new service: `sid-server.py` (~150 lines)

```python
@app.post("/ingest")
def ingest(photo: PhotoRequest):
    # 1. Save to photos/ folder
    save(photo.photos, "photos/live/")

    # 2. Run identify on the new photo via existing pipeline
    result = subprocess.run([
        "docker", "compose", "run", "--rm", "squirrelid",
        "identify", "/photos/live/" + photo.photo_id
    ], capture_output=True)

    # 3. Parse output and return to Pi
    return {"name": parsed.name, "confidence": parsed.confidence}

@app.post("/label")
def label(squirrel_name: str, crop_ids: list):
    """Pi can send labeled confirmations back."""
    subprocess.run(["docker", "compose", "run", "squirrelid",
                    "label", "--ids", *crop_ids, "--name", squirrel_name])
```

### What stays as-is from current code:
- `squirrelid.py` — detect, embed, cluster, evaluate
- SQLite DB at `data/squirrels.db` — detection records, embeddings, names
- Web UI — review/unlabeled crops, naming, personalities
- Stories — nightly drama episodes
- Bench / eval — embedder scoring

## Data flow, end to end

```
1. PIR wakes Pi → frame diff confirms motion
2. YOLOv8n confirms "squirrel present" in ROI
3. Burst 3 photos at full res (camera captures them anyway)
4. Crop each to squirrel bbox + margin, resize longest edge to 800px
5. POST http://<host-ip>:9090/ingest with cropped photos + timestamp

Host:
6. Save photo → data/photos/live/<photo_id>/
7. docker compose run squirrelid identify /data/photos/live/<photo_id>
8. OWLv2 detects squirrel(s) in the crop
9. DINOv2 embeds each detected squirrel → cosine search against DB
10. Best match: name + confidence → returns to Pi

Pi:
11. LED blinks: Bandit (blink-count = 3rd squirrel named, or custom mapping)
12. Log result with timestamp locally
```

## Phased build order

### Phase 1 — Core pipeline (2-3 weeks)
- Pi side: YOLOv8n setup, frame diff, burst capture, HTTP upload to host
- Host side: `/ingest` endpoint, `identify` on received photos
- Manual review in Web UI for new detections
- Goal: one installed camera that sends photos and returns identifications

### Phase 2 — Labeling loop (1 week)
- Web UI already exists for naming clusters → add phone-accessible labeling interface
- When Pi is uncertain (`confidence < 0.6`), push to your phone: "Unknown squirrel near feeder, confirm or deny"
- Confirmed labels feed back into the DB

### Phase 3 — On-Pi inference (optional)
- Distill DINOv2 embeddings → MobileNeXt classifier on Pi (~15MB)
- Cuts latency from seconds (host round-trip) to instant
- Accuracy tradeoff: distilled model won't match host-level quality

### Phase 4 — Multiple cameras + edge cases (stretch)
- Sync multiple Pi cameras at different feeders/locations
- Fox/cat filtering → log non-squirrel visitors separately
- Weatherproof housing, solar power option

## Current repo status (as of planning)

- Branch: `add_test_functions`
- 4 labeled squirrels in DB (no names yet), ~50 photos in homegrown_dataset
- Host: Framework Desktop Ryzen AI Max+ 395, Radeon 8060S (gfx1151) via ROCm
- Models cached: OWLv2-base-patch16-ensemble, DINOv2-base
- Web UI at localhost:8080 for review/labeling
