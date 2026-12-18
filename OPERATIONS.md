# Squirrel ID: operations guide

Run everything from your squirrels folder (the one with `docker-compose.yml`).
In this guide, `sid` means `docker compose run --rm squirrelid`. Add this to `~/.bashrc` if you want the shortcut:

```bash
alias sid='docker compose run --rm squirrelid'
```

## 1. Which folder does it read, and how do I switch off the hyenas?

There are two separate folders, and it helps to keep them apart:

| What | Setting | Where it appears in containers | Default |
|---|---|---|---|
| **Your photos** (input) | `PHOTOS_DIR` in `.env` | `/photos` (read-only) | `./data/photos` |
| **Database, crops, sheets, datasets** (output) | the `./data` folder | `/data` | `./data` |

The hyena demo lives in its own throwaway folder, `data/dev`. It only shows up in the web UI while `.env` contains `UI_DATA=/data/dev`.

### Switch to your real photos

1. Open `.env` and **delete or comment out** the demo line:
   ```
   # UI_DATA=/data/dev
   ```
2. Point `PHOTOS_DIR` at your photo folder (an absolute path on your computer):
   ```
   PHOTOS_DIR=/path/to/your/photos
   ```
3. Recreate the containers so they re-read `.env` (editing `.env` alone does nothing to running containers):
   ```bash
   docker compose up -d --force-recreate ui digest
   ```
4. Ingest your photos into the real database:
   ```bash
   sid ingest /photos
   ```
   The web UI at http://localhost:8080 now shows your squirrels, not the hyenas.

Check which data the UI is showing: `docker compose exec ui env | grep SQUIRREL_DATA`. `/data` is real data and `/data/dev` is the demo.

### Use a different photo folder for one run

Override the setting for a single command instead of editing `.env`:
```bash
PHOTOS_DIR=/path/to/other/photos docker compose run --rm squirrelid ingest /photos
```
The shell variable takes priority over `.env`.

### Keep two experiments from mixing (for example full resolution vs small)

Use a separate data folder. It must live under `./data`, because that is what's mounted:
```bash
docker compose run --rm -e SQUIRREL_DATA=/data/exp_small squirrelid ingest /photos
```
To view it in the UI, set `UI_DATA=/data/exp_small` in `.env` and recreate `ui`. Only the `devdata` demo command requires a folder name starting with `dev`.

### Wipe and start over

Every ingest adds to the same database. To start clean:
```bash
docker compose down
rm data/squirrels.db* && rm -r data/crops data/sheets data/identified
```
This deletes your labels and crops but never your original photos. The hyena demo can be removed with `rm -r data/dev`.

## 2. Testing whether it can tell it's the same squirrel

The model needs something to compare against, so include at least one **different** squirrel as a control. All-same photos with no control can't show you much.

```bash
sid check                      # GPU works? Should say OK
sid ingest /photos             # detect squirrels, crop, compute fingerprints
sid compare --center           # similarity of every crop vs every other
sid cluster                    # groups look-alikes, writes data/sheets/cluster_*.jpg
```

- **`cluster`** is the easiest check. Open `data/sheets/cluster_0.jpg` and so on. If your squirrel's photos land on the same sheet, it works. Lower `--distance` (default 0.35) gives more, purer groups; raise it for fewer, bigger ones.
- **`compare --center`** prints a similarity table. Centering removes the "all squirrels look alike" baseline, so use it. Same-squirrel pairs should score clearly higher than pairs with the control squirrel.
- **Few squirrels found?** Try `sid ingest /photos --threshold 0.1` (detector confidence; the default is 0.2).
- **Did the detector pick the right thing?** In the web UI, the corner button on any thumbnail shows the full photo with the detection box drawn on it.

With labels you get a real score:
```bash
sid label --cluster 0 --name Bandit       # name a whole cluster sheet
sid label --ids 41 57 --name Notch        # or specific crops by id (shown under each thumbnail)
sid eval                                  # top-1 / top-5 accuracy on labeled crops (needs 2+ named squirrels)
sid identify /photos/new                  # name new photos; annotated copies go to data/identified/
```

## 3. Testing resolution and cropping

**Tight crop vs whole image.** The default crops to the detected squirrel. To test with no cropping (the whole frame padded to a square):
```bash
# in .env set SQUIRREL_WHOLE=1, then:
sid reembed          # required after any embedder or preprocessing change
sid eval             # compare with your earlier number
```
Set it back to `0` and run `reembed` again to restore the original behavior. Cropping made little difference on the hyena data, but a small squirrel in a big frame may behave differently, so try both on yours.

**Robustness to image quality.** This simulates crop shifts, brightness, contrast and blur on your own crops and reports whether each altered copy still matches its original:
```bash
sid augtest --copies 5
```
It's the quickest answer to "will it survive a worse camera?".

**Resolution.** There's no dedicated command. Downscale copies of your photos and compare results in a separate data folder:
```bash
mkdir -p data/photos_640
for f in /path/to/photos/*.jpg; do convert "$f" -resize 640x "data/photos_640/$(basename "$f")"; done   # needs ImageMagick on the host
docker compose run --rm -e SQUIRREL_DATA=/data/exp_640 squirrelid ingest /data/photos_640
docker compose run --rm -e SQUIRREL_DATA=/data/exp_640 squirrelid cluster
```
Repeat at 320px and compare `cluster` / `eval` with the full-size run. That tells you the minimum useful camera resolution for the Pi. Label the same squirrels in each run so the `eval` numbers are comparable.

**Other embedder.** Set `SQUIRREL_EMBEDDER` in `.env` (for example `facebook/dinov2-large`), then `sid reembed`.

## 4. Web UI

```bash
docker compose up -d ui        # then open http://localhost:8080
```

- **Review**: unnamed crops grouped by similarity. Select the odd ones out, then Assign name, New squirrel or Not a squirrel. With nothing selected, buttons act on the whole group.
- **Squirrels**: counts and visits per squirrel, rename/merge (using an existing name merges), move or unlabel photos, and a **personality** box per squirrel for the story writer.
- **Visits**: photos within 5 minutes of each other count as one visit.
- **Stories**: generate an episode for a day, view its receipts, send it to phones, delete it.

The UI has no password and only listens on this computer by default. Set `UI_BIND=0.0.0.0` in `.env` only on a trusted network.

## 5. Videos instead of photos

```bash
mkdir -p data/videos           # copy your clips here
docker compose run --rm --entrypoint python3 squirrelid /app/extract_frames.py /data/videos --every 0.5
sid ingest /data/frames
```
Options: `--every 1` (seconds between frames), `--min-change 0` (keep every frame), `--start "2026-11-21 14:05"` (set the clip's start time).

## 6. Drama stories

Settings go in `.env`; see `env.example`. For Ollama on the host:
```
STORY_PROVIDER=openai
STORY_URL=http://host.docker.internal:11434/v1
STORY_MODEL=gemma4:31b
```
Ollama must listen on `0.0.0.0`, not just localhost. After any `.env` change, run `docker compose up -d --force-recreate ui digest`.

```bash
S="docker compose run --rm --entrypoint python3 ui /app/stories.py"
$S facts                       # the fact sheet the writer is given (truth)
$S prompt                      # the exact text sent to the model
$S generate                    # write today's episode  (--day 2026-11-21 for another day)
$S list                        # past episodes
$S send                        # push the latest episode to phones (--id N for a specific one)
docker compose up -d digest    # automatic episode every day at STORY_TIME (default 18:00)
```

Phone setup (`STORY_NOTIFY` plus the matching variables in `.env`): Telegram (`TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`, comma-separate for your wife), Discord (`DISCORD_WEBHOOK_URL`), or ntfy (`NTFY_TOPIC`).

## 7. Hyena demo (proof of concept)

```bash
docker compose run --rm -e SQUIRREL_DATA=/data/dev squirrelid devdata /data/bench/SpottedHyenaID109 --reset
echo "UI_DATA=/data/dev" >> .env
docker compose up -d --force-recreate ui
```
Loads 8 hyenas as stand-in squirrels with a made-up week of visits. To leave the demo, follow section 1 ("Switch to your real photos").

## 8. Housekeeping and troubleshooting

```bash
docker compose build                                   # after changing Dockerfile or requirements.txt
docker compose run --rm --entrypoint bash squirrelid   # debug shell
docker compose logs -f ui                              # watch the web server
```

- **"0 new image(s)"**: `PHOTOS_DIR` in `.env` points at the wrong folder, or you haven't recreated the containers since editing it.
- **Story is instant and basic**: the container still has the template writer. Recreate it after editing `.env`.
- **Offline use**: once models are downloaded, set `HF_HUB_OFFLINE=1` in `.env`. Photos and the database never leave `./data`. The only outside traffic is model downloads, plus your chosen phone service when sending a story.
- **Git is adding thousands of files**: use the `.gitignore` provided (it excludes `data/`, `photos/` and `.env`).
- After changing `SQUIRREL_EMBEDDER` or `SQUIRREL_WHOLE`, always run `sid reembed`.
