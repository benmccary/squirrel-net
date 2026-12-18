# Hardware Build Guide — Indoor Squirrel Camera on Pi 5

## Setup for a Raspberry Pi 5 + Camera Module 3, indoors

No power budget calculations needed since it will be plugged into a wall outlet.
This guide covers getting the Pi running and capturing images from an indoor window feeder station.

---

## Step 1: Flash Raspberry Pi OS to SD Card

You do not need to download an ISO or use third-party tools. Use **Raspberry Pi Imager**:

1. Go to [https://www.raspberrypi.com/software/](https://www.raspberrypi.com/software/)
2. Download Raspberry Pi Imager (Windows, macOS, Ubuntu, or .deb for other Linux distros)
3. Install and open it
4. Insert your microSD card into your computer's SD card slot (or USB adapter)
5. Click **"Choose OS"** → **Raspberry Pi OS (other)** → **Raspberry Pi OS Lite (64-bit)**
   - Lite = no desktop environment, just the terminal. You SSH into it from your main machine.
6. Click **"Choose Storage"** → select your microSD card (**double check this is correct**)
7. Click the **gear icon** (advanced settings) in the bottom left before writing to configure:
   - Set a hostname (e.g., `squirrel-cam`)
   - Enable SSH and set username/password (default: `pi` / `raspberrypi`, or choose your own)
   - Configure WiFi SSID and password for your indoor network
8. Click **Write** and confirm

The whole process takes about 5-10 minutes depending on your card speed.

### SD Card requirements
- Class 10 UHS-I rated card, at least 32GB (write-intensive image capture fills cards fast)
- SanDisk High Endurance or Samsung PRO Endurance are ideal for continuous writing

---

## Step 2: Assemble the Hardware

1. **Power off** the Pi before connecting anything
2. **Connect the camera module:**
   - Open the ribbon cable latch on the Pi 5's CSI connector (lift it up)
   - Insert the ribbon with the blue side facing the text on the connector (metal contacts face down into the connector)
   - Push the latch back down to secure
3. **Mount the camera** near your feeder window so squirrels walk through frame
4. **Power on:** plug in the USB-C power adapter (27W recommended for Pi 5)

### Parts list
| Item | Cost estimate | Notes |
|------|---------------|-------|
| Raspberry Pi 5 (4GB or 8GB) | $60-80 | Any RAM size works; 4GB is plenty |
| Camera Module 3 | $25-35 | Comes with ribbon cable and mounting bracket |
| microSD card (32GB+) | $8-15 | High endurance preferred |
| USB-C power adapter (27W) | $10-15 | Can reuse a phone charger that supports high-wattage USB-PD |
| Small project box | $5-10 | Optional, to hide wires/keep dust out |

---

## Step 3: First Boot and SSH

1. Insert the SD card into the Pi 5 (slot on the edge of the board)
2. Connect power — green LED will blink as the OS boots
3. Find the Pi's IP address on your network:
   - Check your router's DHCP client list, or
   - Run `nmap -sn 192.168.1.0/24` from your host machine (adjust for your subnet)
   - Or check the Pi Imager "Device Discovery" feature — it shows IPs on your network
4. SSH in:
   ```bash
   ssh pi@squirrel-cam.local  # or use the IP address
   ```

---

## Step 4: Verify the Camera Works

Once logged in:
```bash
# Update packages (optional)
sudo apt update && sudo apt upgrade -y

# Install camera tools
sudo apt install -y raspberrypi-kernel-headers libcamera-apps

# Take a test photo
libcamera-still -o /tmp/test.jpg --width 1920 --height 1080

# Verify it exists
ls -lh /tmp/test.jpg
```

If the camera doesn't work:
- Check ribbon cable is seated firmly and oriented correctly (blue side up, text visible)
- Run `libcamera-hello --viewfinder-width 640 --viewfinder-height 480` to verify live view

---

## Step 5: Create Image Capture Script

SSH into the Pi and create a capture script. This is a simple version that takes photos every few seconds while active (no motion detection yet):

```bash
ssh pi@squirrel-cam.local
mkdir -p /home/pi/squirrelcam/scripts
```

Create `/home/pi/squirrelcam/scripts/capture.py` with these contents:

```python
import subprocess, time, os, json, sys
from datetime import datetime

CAPTURE_DIR = "/home/pi/squirrelcam/outbox"
UPLOAD_URL = "http://<your-host-ip>:8000/upload"  # Will be filled in once host API exists
INTERVAL = 2  # seconds between captures when active
ACTIVE_HOURS = (5, 21)  # only capture during daylight hours

os.makedirs(CAPTURE_DIR, exist_ok=True)

count = 0
while True:
    hour = datetime.now().hour
    
    if ACTIVE_HOURS[0] <= hour < ACTIVE_HOURS[1]:
        timestamp = datetime.now().isoformat()
        fname = f"squirrel_{timestamp.replace(':', '-')}.jpg"
        filepath = os.path.join(CAPTURE_DIR, fname)
        
        try:
            # Capture with libcamera
            subprocess.run(
                ["libcamera-still", "-o", filepath, "--width", "2592", "--height", "1944", "--quality", "85"],
                check=True, timeout=10
            )
            
            size = os.path.getsize(filepath)
            print(f"[{timestamp}] captured {fname} ({size/1024:.0f}KB)")
            
            # Upload to host (will be implemented once Task 1 is complete)
            # requests.post(UPLOAD_URL, files={"image": open(filepath, "rb")}, data={"timestamp": timestamp})
            
            count += 1
            
        except subprocess.TimeoutExpired:
            print(f"[{timestamp}] capture timed out, retrying...")
        except Exception as e:
            print(f"[{timestamp}] error: {e}")
    
    time.sleep(INTERVAL)
```

To test without uploading yet, just comment out the `requests.post` line and run:

```bash
python3 /home/pi/squirrelcam/scripts/capture.py
```

This will capture one photo every 2 seconds during hours 5AM-9PM. The Pi Camera Module 3 takes 1080p/4K photos at ~5MB each — expect about 900 photos per active day (~7.5GB/day). You'll want to rotate photos or delete them from the Pi once they're on the host.

---

## Step 6: Make It Persistent (Optional)

To run capture automatically after reboot, create a systemd service:

```bash
sudo nano /etc/systemd/system/squirrel-cam.service
```

Contents:
```ini
[Unit]
Description=Squirrel Image Capture
After=network-online.target

[Service]
Type=simple
User=pi
ExecStart=/usr/bin/python3 /home/pi/squirrelcam/scripts/capture.py
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
```

Enable it:
```bash
sudo systemctl daemon-reload
sudo systemctl enable squirrel-cam.service
sudo systemctl start squirrel-cam.service
```

Check status: `journalctl -u squirrel-cam.service -f`

---

## Next Steps

Once the Pi is capturing images, you'll need:

1. **Task 1 complete** — host inference API (`server.py`) to receive and analyze photos
2. **Photo rotation** — scripts to move old images from SD card or upload them to keep storage manageable
3. **Motion detection** (optional) — YOLOv8n on the Pi to reduce capture frequency from every 2s to only when squirrels appear

The key bottleneck is labeled data, not capture infrastructure. Getting 10+ known squirrels into the pipeline and labeling them matters more than perfect capture hardware.
