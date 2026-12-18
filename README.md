# squirrelid

Tell individual squirrels apart from yard photos. Runs in Docker on a Framework Desktop
(Ryzen AI Max+ 395, Radeon 8060S / gfx1151) via ROCm. Later, a Raspberry Pi just drops
photos into a folder (or syncs them) and this same pipeline processes them.

## How it works

The system has two stages: **capture** (on the Pi) and **filtering** (on the desktop).

1. **Capture**: The Raspberry Pi watches for motion (ROI on the feeder area only), takes burst photos,
   and rsyncs them to `photos/inbox/` on the desktop. No neural networks run on the Pi — it uses a
   lightweight `--no-detect` mode (~127MB memory).
2. **Filter**: A systemd timer runs `classify_squirrels.py` every 4 hours on the desktop. It launches a
   Docker container with YOLO11x (via ultralytics on ROCm GPU) that scans inbox photos and moves them
   to `squirrels/` or `not-squirrels/` based on animal detection confidence.
3. **Identify**: The remaining squirrel photos are processed by the squirrel ID pipeline (embed + cluster).

### Desktop filtering

```bash
# Check timer status
systemctl --user list-timers | grep squirrel

# Run classification manually now
./classify_now.sh

# View classified photos
ls photos/squirrels/
ls photos/not-squirrels/
```

The Docker image `squirrel-detector:latest` (extends `squirrelid:dev`) contains YOLO11x via ultralytics.
It detects COCO animal classes: bird, cat, dog, horse, sheep, cow, elephant, bear, zebra, giraffe, plus
any custom classes configured on the Pi (Rabbit, Raccoon, Fox). Photos with any detected animal at
confidence >= threshold are kept as potential squirrel candidates.

Configure the detection in `config.env` on the Pi:

| Setting | Example | Description |
|---|---|---|
| `SQUIRREL_CLASSES` | `bird,cat,dog,bear,Rabbit,Raccoon,Fox` | Animal classes to keep |
| Photos stay in inbox | Classify manually, then check `photos/squirrels/` and `photos/not-squirrels/` |

## Pi setup (motion-only, no detection)

The Pi runs motion detection only — no neural network loading. The service file uses `--no-detect`:

```bash
# On the Pi: verify --no-detect is in place
grep ExecStart /etc/systemd/system/squirrelcam.service

# After making changes:
sudo systemctl daemon-reload
sudo systemctl restart squirrelcam
```

Config (`~/squirrelcam/config.env`):

| Setting | Example | Description |
|---|---|---|
| `SQUIRREL_CLASSES` | `bird,cat,dog,bear,Rabbit,Raccoon,Fox` | Animal classes to forward (not filtered on Pi) |
| Desktop receives photos in `inbox/`, then the desktop's systemd timer runs YOLO filtering every 4h.

3. **Identify**: The remaining squirrel photos are processed by the squirrel ID pipeline (embed + cluster).

Be realistic: generic embeddings pick up pose, lighting and background as much as identity, so
expect messy clusters at first. The fix is the labeled data you're collecting now: once you have
a few dozen verified crops per squirrel, fine-tune the embedder with metric learning (triplet /
ArcFace loss). Individual cues that work: tail shape and thickness, ear nicks, scars,
color morph (grey/black/fox), belly and face markings.

## Host prerequisites

- Recent Linux kernel + amdgpu driver (a current distro kernel is generally fine for Strix Halo).
- Docker + compose plugin. Your user must be able to access `/dev/kfd` and `/dev/dri`
  (groups `video` and `render`).
- Find the render GID and export it: `export RENDER_GID=$(getent group render | cut -d: -f3)`

## Run it

```bash
mkdir -p data/photos            # put test photos here (jpg/png)
docker compose build

docker compose run --rm squirrelid check            # GPU smoke test: must say OK
docker compose run --rm squirrelid ingest /data/photos
docker compose run --rm squirrelid cluster          # writes data/sheets/cluster_*.jpg
# look at the sheets, then name them:
docker compose run --rm squirrelid label --cluster 0 --name Bandit
docker compose run --rm squirrelid label --cluster 3 --name Notch
# a sheet mixing two squirrels? relabel specific crops by id (#123 shown under each thumb):
docker compose run --rm squirrelid label --ids 41 57 --name Notch
docker compose run --rm squirrelid identify /data/new_photos   # annotated copies in data/identified/
docker compose run --rm squirrelid eval
```

Tunables: `cluster --distance` (lower = more, purer clusters), `identify --min-sim`
(higher = more "unknown"; by default it is chosen from your labeled crops), `ingest --threshold` (detector confidence). Models can be swapped via
`SQUIRREL_DETECTOR` / `SQUIRREL_EMBEDDER` env vars (e.g. `facebook/dinov2-large`).

Debug shell: `docker compose run --rm --entrypoint bash squirrelid`

## Troubleshooting

- `check` says GPU not available: confirm `ls /dev/kfd /dev/dri`, group membership, and `RENDER_GID`.
  Silent CPU fallback is the classic Strix Halo failure; the code still works but is slow.
  `rocm/pytorch:latest` can drift, so pin a tag that works.
- `invalid device function`: the PyTorch build lacks gfx1151 kernels; use a ROCm 7.x image.
- Hangs / crashes on first kernels: try `HSA_ENABLE_SDMA=0`, and check your kernel version
  (some Strix Halo reports needed `amdgpu.cwsr_enable=0` on older kernels).
- Model weights are downloaded once into the `hf-cache` volume (needs internet on first run).

## Data collection tips for the Pi

- Capture bursts (3-5 frames) when the motion sensor fires; different angles of the same visit are gold.
- Keep the file mtime/EXIF timestamp: `eval` uses it to avoid scoring near-duplicate frames.
- Same camera position and decent light (or IR consistently) makes identification much easier.

## Choosing an embedder: test on a public dataset first

The embedder turns a photo into a vector; the quality of those vectors decides how well individuals
are separated. Two are supported out of the box:

- `facebook/dinov2-base` (default): a general-purpose vision model.
- `hf-hub:BVRA/MegaDescriptor-L-384`: **MegaDescriptor**, trained specifically so photos of the same
  individual animal land close together, across many species. Not trained on squirrels.

No public squirrel re-ID dataset exists (that I could find), so use a similar public dataset to compare
the two, then check the winner on your own photos. Keep `HF_HUB_OFFLINE=0` while downloading.

```bash
docker compose build
# download a small dataset (spotted hyenas, 109 individuals) and export folder-per-individual
docker compose run --rm --entrypoint python3 squirrelid /app/fetch_dataset.py SpottedHyenaID109
# score both embedders on it
docker compose run --rm squirrelid bench /data/bench/SpottedHyenaID109
```

`bench` reports top-1/top-5 retrieval, average same- vs different-individual similarity and AUC, both
raw and "centered" (shared component removed). Pick the embedder with the best numbers, then set it:
`SQUIRREL_EMBEDDER=hf-hub:BVRA/MegaDescriptor-L-384` in `.env` and run `reembed` to rebuild stored vectors
(the database refuses to mix vectors from different embedders).

Other datasets: any class name from the wildlife-datasets docs works with `fetch_dataset.py`
(e.g. `LeopardID102`; datasets hosted on Kaggle need a Kaggle login and are not supported here).
Your own labeled photos work too: put them in `data/bench/mine/<squirrel name>/*.jpg` and run
`bench /data/bench/mine --detect`.

Note: hyenas and leopards have spot patterns, which is an easier cue than anything squirrels have. A good
score there shows the pipeline and embedder work; it does not guarantee the same accuracy on squirrels.

### Reading the `bench` table

Each embedder is scored twice per preprocessing mode: `[crop]` uses the model's default preprocessing,
which centre-crops the image (it can cut off a squirrel's tail), and `[whole]` pads the image to a square and
resizes it without cropping. `yardN` is top-1 accuracy when only N random individuals are present
(default 8, averaged over 200 random draws), which is closer to a real backyard than a 100-way test.
Change them with `--yard` and `--trials`, or limit the modes with `--preproc whole`.

If `[whole]` wins, turn it on for the real pipeline with `SQUIRREL_WHOLE=1` in `.env`, then run `reembed`.

### Other test commands

- `augtest`: do stored crops match their own altered copies (crop/brightness/blur) better than other
  squirrels? Needs at least 2 crops.
- `compare --center`: like `compare`, with the shared component removed.

## Privacy: what stays on your machine

Photos, crops, vectors and the database stay in `./data`. The code uploads nothing. Network access is only
used to download models and datasets from Hugging Face, and (at build time) the base image and Python
packages. Once models are cached, set `HF_HUB_OFFLINE=1` in `.env` to block the network entirely.
Hugging Face download telemetry is disabled in `docker-compose.yml`.

## Web UI: review and label your squirrels

```bash
docker compose build
docker compose up -d ui          # then open http://localhost:8080
```

The UI reads and writes the same database as the command-line tool, and loads no models, so it needs no GPU.

- **Review**: crops nobody has named yet, grouped by how similar they look. Click photos to select the ones
  that do not belong, then **Assign name**, **New squirrel**, or **Not a squirrel**. With nothing selected,
  the buttons act on the whole group. If a group closely matches a squirrel you already named, an
  **Assign to ...** button appears. The *looseness* slider changes how aggressively crops are merged
  (lower = stricter groups); **Auto** picks a value from your data.
- **Squirrels**: everything you have named, with counts and visits. Select photos to move them to another
  name, send them back to Review (**Unlabel**), or mark them as not squirrels. **Rename / merge** renames a
  squirrel, and using an existing name merges the two. Crops marked "not a squirrel" are listed at the bottom
  and can be restored.
- **Visits**: frames within 5 minutes of each other count as one visit, newest first.
- The corner button on any photo opens the full source photo with the detection box drawn on it, which is the
  quickest way to see whether the detector found the right thing.

After you have named some squirrels, run `docker compose run --rm squirrelid eval` and `identify` as before:
the names you set here are the labels they use. The more you label, the better the suggestions.

The UI has no password. By default it only listens on this computer (`localhost`). Set `UI_BIND=0.0.0.0` in
`.env` only on a network you trust (for example to label from a phone on your home Wi-Fi), and `UI_PORT` to
change the port.

### Try the UI before you have your own photos

Load some benchmark photos as stand-in crops into a separate, throwaway data folder (the command refuses to
write stand-in data anywhere that is not named `dev...`):

```bash
docker compose run --rm -e SQUIRREL_DATA=/data/dev squirrelid devdata /data/bench/SpottedHyenaID109 --n-ids 15 --per-id 9
echo "UI_DATA=/data/dev" >> .env
docker compose up -d --force-recreate ui
```

Three individuals are pre-named so you can see the "looks like ..." suggestions. When you are done, delete the
`UI_DATA=` line from `.env`, run `docker compose up -d --force-recreate ui` again, and optionally
`rm -r data/dev`.

## Drama episodes: personalities and daily updates to your phones

Each night the system turns the day's sightings into a reality-TV episode. It works in two steps so the
drama never lies about the facts: first it builds a **fact sheet** from the database (who showed up, when,
how many visits, who is back after days away, who arrived right after whom, unidentified visitors), then a
**writer** turns it into gossip. The writer may invent feelings and quotes but not events, and every
episode has a collapsible **"The receipts"** list showing what really happened.

1. **Name squirrels** in the Review tab, then in the **Squirrels** tab write a personality for each one
   (for example: *"Dramatic, entitled, convinced every peanut is hers."*) and press **Save personality**.
2. Open the **Stories** tab, pick a day and press **Generate episode**.
3. Optional: set up a better writer and phone delivery below, then `docker compose up -d digest` for an
   automatic episode every day at `STORY_TIME` (default 18:00, in your `TZ`).

Command line equivalents (run `docker compose run --rm --entrypoint python3 squirrelid /app/stories.py ...`):
`facts`, `prompt`, `generate`, `send`, `daily`, `schedule`, `list`.

**Writers** (`STORY_PROVIDER` in `.env`):

- `template`: built in, no AI, so the output is simple and repetitive. Good for checking the plumbing.
- `openai`: any OpenAI-compatible server, which keeps everything on your machine. For Ollama on the host:
  `STORY_URL=http://host.docker.internal:11434/v1` and `STORY_MODEL=<a model you pulled>`.
- `anthropic`: Claude through the API (`STORY_API_KEY`). This sends the text fact sheet and personalities to
  Anthropic, never photos. Skip it if you want nothing to leave your network.

**Phones** (`STORY_NOTIFY` in `.env`):

- `telegram`: talk to @BotFather to create a bot and copy the token into `TELEGRAM_BOT_TOKEN`; send your bot
  a message (your wife too), then open `https://api.telegram.org/bot<token>/getUpdates` to find each chat id
  and put them in `TELEGRAM_CHAT_ID` separated by commas.
- `discord`: create a webhook in a channel (Channel settings, Integrations) and set `DISCORD_WEBHOOK_URL`.
- `ntfy`: install the ntfy app, subscribe to a long random topic name and set `NTFY_TOPIC`.

Delivery uses the internet (Telegram, Discord or ntfy), which is the one place the story feature talks to an
outside service, and only with the episode text.

### Proof of concept with the hyena dataset

```bash
docker compose run --rm -e SQUIRREL_DATA=/data/dev squirrelid devdata /data/bench/SpottedHyenaID109 --reset
echo "UI_DATA=/data/dev" >> .env
docker compose up -d --force-recreate ui
```

This loads 8 hyenas as stand-in squirrels (3 pre-named with personalities, the rest unnamed) and a made-up
week of visits: Bandit comes every day, Duchess disappears for three days and returns today, Chunk keeps
showing up right after Bandit. Open the Stories tab and generate an episode. The photos are real
hyena crops, but the timeline is simulated, so the drama is a demonstration of the pipeline.

**Honest limits right now:** stories only use names you assigned by hand (automatic identification of new
photos is not saved to the database yet, so for a real daily loop you label in the UI first). "Behaviour" means
appearances, timing and overlaps; it cannot see actions like eating or fighting (that would need a
video-capable vision model later).

## Getting your first photos: video clips

Prop a phone at the window and record a few minutes of the feeder, then turn the clip into stills:

```bash
mkdir -p data/videos             # copy your .mp4/.mov clips here
docker compose run --rm --entrypoint python3 squirrelid /app/extract_frames.py /data/videos --every 0.5
docker compose run --rm squirrelid ingest /data/frames
docker compose up -d ui
```

`extract_frames.py` keeps a frame only when the picture changed (so an empty feeder produces nothing).
Useful options: `--every 1` (seconds between candidate frames), `--min-change 0` (keep every candidate),
`--start "2026-11-21 14:05"` (set the clip's start time; otherwise it is estimated from the file's modified
time and length). Frame times are stored so Visits and `eval` see the right order.

Shoot through the glass as you will with the final camera: how well detection works through your actual window
is the biggest unknown right now. If few squirrels are found, try `ingest --threshold 0.1`.
