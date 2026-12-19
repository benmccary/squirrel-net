# Squirrel Camera — Command Reference

## Pi (Raspberry Pi) — SSH First

```bash
# Connect to Pi
ssh pi@home-pi

# Check camera service
systemctl status squirrelcam           # live service status
journalctl -u squirrelcam --tail=20    # recent logs

# Restart after config changes
sudo systemctl daemon-reload && sudo systemctl restart squirrelcam

# Check outbox (photos waiting to send)
ls ~/squirrelcam-pi/squirrelcam/outbox/

# Check config
cat ~/squirrelcam-pi/squirrelcam/config.env

# Manual photo capture (for testing)
libcamera-still -o /tmp/test.jpg --imx477
```

## Desktop — Photos & Classification

### Inbox (photos arriving from Pi)
```bash
ls ~/dev/squirrel-net/photos/inbox/

# Send stuck outbox manually
rsync -avz --remove-source-files -e 'ssh -o BatchMode=yes' \
  pi@home-pi:~/squirrelcam-pi/squirrelcam/outbox/ \
  ~/dev/squirrel-net/photos/inbox/
```

### Classifier
```bash
cd ~/dev/squirrel-net
python classify_squirrels.py           # classify all inbox photos
python classify_squirrels.py --dry-run  # count without moving
```

### Desktop systemd timer (auto-classifies every 4h)
```bash
systemctl --user status squirrel-classify.timer
systemctl --user start squirrel-classify.timer    # start now
systemctl --user stop squirrel-classify.timer      # pause
journalctl --user-unit=squirrel-classify --tail=10
```

## Common Issues

| Symptom | Fix |
|---------|-----|
| Outbox stuck at N photos | Manual rsync above, or restart Pi service |
| Config changes not taking effect | `sudo systemctl daemon-reload && restart squirrelcam` |
| New photos in inbox not classified | Run `python classify_squirrels.py` manually; check timer status |
| Service won't start after config change | Check `config.env` is valid INI format (no spaces around `=`) |
