# Squirrel ID System — Build Tasks

## Status

No tasks complete yet.

## Task 1: Host Inference API (server.py)

Wrap the existing `squirrelid.py` identify logic as a FastAPI/Uvicorn HTTP endpoint.

- [ ] Create server.py with a `/predict` POST endpoint
- [ ] Accept uploaded image -> return matched individuals with confidence scores
- [ ] Use existing DB and models from squirrelid pipeline
- [ ] Add `/health` endpoint for systemd monitoring
- [ ] Run as a docker-compose service alongside `squirrelid`

**Dependencies:** None -- uses existing pipeline code directly.

## Task 2: Pi Camera Firmware (squirrel_cam.py)

Capture firmware for Raspberry Pi + camera module + PIR sensor.

- [ ] Implement PIR motion detection loop
- [ ] Burst capture (3-5 images at trigger)
- [ ] HTTP POST to host with image blobs + metadata (timestamp, confidence)
- [ ] Optional: Pi-side YOLOv8n pre-screening for speed filtering
- [ ] Config via YAML/env (host URL, PIR pin, burst count)
- [ ] Run as systemd service on Raspberry Pi

**Dependencies:** Depends on Task 1 endpoint contract being agreed upon.

## Task 3: Sid-server Host Relay (sid-server.py)

HTTP receiver + async pipeline dispatch on the host.

- [ ] HTTP POST receiver at `/upload` endpoint
- [ ] Write incoming crops to disk with timestamps
- [ ] Dispatch to existing squirrelid identify pipeline (Task 1)
- [ ] Rate limiting and image retention policy
- [ ] Optional: webhook callback when processing completes
- [ ] Run as separate docker-compose service

**Dependencies:** Depends on Task 1 being stable.

## Task 4: Hardware Build Guide (HARDWARE.md)

Research and document the physical build.

- [ ] Parts list (Raspberry Pi 4 + HQ Camera or official PI Cam 3)
- [ ] PIR sensor wiring diagram
- [ ] Power budget calculations (solar/battery option?)
- [ ] Weatherproof housing recommendations
- [ ] Network setup (WiFi vs wired feeder station)
- [ ] Step-by-step assembly instructions

**Dependencies:** Independent -- can be researched in parallel.

## Parallelization Strategy

| Phase | Tasks | Notes |
|-------|-------|-------|
| Start | Task 1 + Task 4 | Working inference server while hardware gets ordered |
| Next | Task 2 | Pi firmware once endpoint contract is clear |
| End | Task 3 | Relay server once host API is stable |

## Current State (2026-12-17)

- Existing code: `squirrelid.py` CLI pipeline, `webapp.py` UI, `docker-compose.yml`
- Tested on homegrown dataset: 2 squirrels, 4 images each -- pipeline ingests and compares correctly
- No public squirrel ID datasets found (searched HuggingFace, Zenodo, Kaggle, GitHub)
