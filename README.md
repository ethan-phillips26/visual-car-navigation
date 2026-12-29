# Camera Car Navigation

Car positioning from a camera, without GPS. A Raspberry Pi estimates the car's motion from video,
vehicle speed and a gyro, matches it to OpenStreetMap roads, and sends the position to an iPhone over
USB, so that ordinary navigation apps can use it.

**Status: experimental.** The positioning has been scored on recorded public drives only. The Pi setup,
the live sensors and CarPlay have not been tested. Do not rely on it for directions.

## How it works

1. **Camera motion** (`carnav/tracker.py`, `carnav/solver.py`): points tracked between frames give the
   turn and the distance travelled.
2. **Fusion** (`carnav/fusion.py`): the gyro measures turns; the camera and quiet stops correct its zero.
3. **Speed** (`carnav/speed.py`): an OBD-II adapter gives the distance driven.
4. **Map matching** (`carnav/filter.py`, `carnav/roadmap.py`): a particle filter keeps the positions that
   fit the road map.
5. **Phone** (`scripts/phone_location.py`): positions go to the iPhone through Apple's developer
   location simulation.

It needs a known starting position and heading. After that it remembers where it stopped.

## Results

Error in metres, five runs per drive. "Lost" counts runs that were ever more than 300 m off.

| Drives | Sensors | Median | 95% under | Worst | Lost |
|---|---|---|---|---|---|
| comma2k19, 12 drives | speed + gyro + camera | 7.4 | 34 | 83 | 0 of 60 |
| | speed + camera | 12.4 | 348 | 2645 | 9 of 60 |
| | camera only | 35 | 5654 | 13398 | 26 of 60 |
| Boreas and PIE, 5 drives | speed + gyro + camera | 6.3 | 139 | 1283 | 4 of 25 |
| | speed + camera | 8.9 | 2271 | 3936 | 10 of 25 |
| | camera only | 43 | 2311 | 3525 | 15 of 25 |

These drives were also used during development, so the numbers are optimistic. The held-back test
drives have not been scored. OBD speed is simulated on comma2k19.

## Layout

| Folder | Contents |
|---|---|
| `carnav/` | positioning library and sensor drivers |
| `tools/` | record, calibrate, make maps, replay, navigate |
| `scripts/` | iPhone location sender |
| `ios/` | iPhone app that records test drives |
| `deploy/` | Raspberry Pi installer and service |
| `eval/` | scoring on public datasets |
| `experiments/` | earlier prototypes; some are used by the evaluation tools |
| `tests/` | tests with stand-in hardware |

## Install and test

```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python tests/test_car_software.py
```

## Send a position to an iPhone

Needs iOS 17.4 or later, Developer Mode on, and a computer the phone trusts.

```
.venv/bin/python scripts/phone_location.py --line LAT LON
```

This plays a 500 m drive north and then holds the last position. Ctrl+C returns the phone to its real
location. If nothing moves, run `.venv/bin/pymobiledevice3 mounter auto-mount` (needs internet) and
try again.

## Hardware

- Raspberry Pi 4 with Raspberry Pi OS Lite 64-bit (Trixie)
- Raspberry Pi Camera Module 3 (standard lens), fixed rigidly behind the windshield
- OBD-II USB adapter, such as OBDLink EX or vLinker FS
- LSM6DSOX gyro board: VIN to pin 1, GND to pin 9, SDA to pin 3, SCL to pin 5
- iPhone on one of the Pi's USB-A ports

## Set up the Pi

1. Flash the OS with a user `nav`, host name `navpi` and SSH enabled. For data that survives power
   cuts, add an ext4 partition labelled `navdata`. The first boot normally grows the root partition over
   the whole disk; remove `resize` from `cmdline.txt` beforehand to leave room.
2. Copy the program and install it:
   ```
   ssh nav@navpi.local mkdir -p visualcarnav
   scp -r carnav scripts tools deploy requirements.txt nav@navpi.local:visualcarnav/
   ssh -t nav@navpi.local 'sudo ./visualcarnav/deploy/install.sh && sudo reboot'
   ```
3. Pair the phone, on the Pi, with the phone unlocked:
   ```
   /opt/nav/venv/bin/pymobiledevice3 lockdown pair
   ```
4. Make a road map on a computer and copy it over. This sends the area to a public OpenStreetMap server;
   `--from-pbf` uses a downloaded state file instead (needs `pip install osmium`).
   ```
   .venv/bin/python tools/get_map.py --around LAT LON --radius 40 -o map.npz
   scp map.npz nav@navpi.local:/data/nav/
   ```

## Calibrate

Stop the service first: `sudo systemctl stop carnav`. On the Pi, `PY=/opt/nav/venv/bin/python` and
`T=/opt/nav/tools`.

1. Print the board from `tools/calibrate.py board -o board.pdf` and tape it to something flat.
2. Record it for 90 s, near and far, tilted, and in every corner of the picture:
   ```
   $PY $T/record.py /data/nav/calib --size 1152x648 --obd none --imu none --seconds 90
   ```
3. Record the gyro with the car parked and level:
   ```
   $PY $T/record.py /data/nav/calib --camera none --seconds 20
   ```
4. Copy both folders to the computer, then (`--height` is the lens height above the road in metres):
   ```
   .venv/bin/python tools/calibrate.py camera BOARD_DRIVE -o camera.json --height 1.25
   .venv/bin/python tools/calibrate.py gyro PARKED_DRIVE -o camera.json
   scp camera.json nav@navpi.local:/data/nav/
   ```

## Record and score a drive

1. Set `MODE=record` in `/data/nav/nav.env` and run `sudo systemctl restart carnav`.
2. Stand still for 15 s, then drive. Log GPS on a phone as GPX, with location simulation off.
3. Copy the drive to the computer and score it:
   ```
   .venv/bin/python tools/import_ref.py DRIVE_DIR track.gpx
   .venv/bin/python tools/navigate.py --map map.npz --replay DRIVE_DIR >/dev/null
   ```

## Record a drive with an iPhone

The app in `ios/` records video, motion sensors, GPS and ARKit's own tracking in the format below, so
the positioning can be tried without any other hardware. GitHub Actions builds it as an unsigned `.ipa`
(the `ios` workflow); a sideloading tool signs and installs it.

1. Fix the phone rigidly behind the windshield, sideways with the charging port on the right, with the
   horizon near the yellow line. Set the lens height above the road.
2. Turn off location simulation. Press Record, stay parked for 15 s, then drive. The app must stay on
   the screen.
3. Copy the drive over USB. The sideloading tool may have changed the app's identifier; `list` shows it.
   ```
   .venv/bin/pymobiledevice3 apps list | grep -i carnav-recorder
   .venv/bin/pymobiledevice3 apps pull --documents APP_ID /Documents/drive_0001 drives
   ```
4. Choose where the speed comes from (`gps`, `arkit` or `none`) and score it:
   ```
   .venv/bin/python tools/import_phone.py drives/drive_0001 --speed arkit
   .venv/bin/python tools/navigate.py --map map.npz --replay drives/drive_0001 >/dev/null
   ```

## Navigate live with an iPhone

The computer reads the app's files over USB while it records, so the app needs no change. It keeps
recording as well: about 2 GB an hour on the phone.

1. Open the app outside the car, point the back of the phone the way the car faces and tap Capture
   heading. Mount the phone, plug it in and press Record. Check that data arrives:
   ```
   .venv/bin/python -m carnav.phone
   ```
2. Start it, then stay parked for 15 s. `--view` shows the position at http://127.0.0.1:8765.
   ```
   .venv/bin/python tools/navigate.py --map map.npz --phone --start-gps --view --log-dir logs >/dev/null
   ```

The way the car faces is the heading captured in the app, if the program starts within a minute of
Record. Otherwise it is the compass in the mounted phone, which the car's metal and magnetic mounts can
disturb. Check the heading it prints, and give `--heading DEG` (0 north, 90 east) if it is wrong.

`--start-gps` takes only the start from the phone's GPS; use `--start LAT LON --heading DEG` to do
without. After that GPS is only compared with, never used. Speed comes from ARKit unless
`--phone-speed` says `gps` or `none`. The app must stay on the phone's screen, so Google Maps cannot be
open on that phone's screen at the same time.

## Navigate

Set `MODE=navigate` in `/data/nav/nav.env`, then give the start once (heading in degrees, 0 north,
90 east):

```
$PY $T/navigate.py --state /data/nav/state.json --set-start LAT LON HEADING
sudo systemctl restart carnav
journalctl -u carnav -f
```

Start parked and wait 15 s before driving. A passenger should watch the map. Logs are in
`/data/nav/logs`.

Once everything works, `sudo raspi-config nonint do_overlayfs 0 && sudo reboot` makes the system
read-only so power cuts cannot damage it. `/data` stays writable if it is on its own partition.

## Recording format

```
drive_0001/
  meta.json     camera, gyro mounting, notes
  video.mjpeg   grey JPEG pictures, one after another
  frames.csv    t,offset,bytes          where each picture is in video.mjpeg
  obd.csv       t,kmh                   speed from the adapter
  imu.csv       t,gx,gy,gz,ax,ay,az     gyro in rad/s, accelerometer in m/s^2, sensor axes
  ref.csv       t,lat,lon               reference position, added by tools/import_ref.py or import_phone.py
  record.log    messages from the recorder
```

The iPhone app also writes `gps.csv` (position, accuracy, speed, course, and whether the location was
simulated) and `arkit.csv` (position in metres, rotation, and state: 2 tracking, 1 limited, 0 none) and
`compass.csv` (where the camera points, degrees from true north, and accuracy: 2 high to -1 uncalibrated).

`t` is seconds on one monotonic clock shared by all files, not the time of day. Files are only appended
to, and readers skip whatever a power cut left half written.

`meta.json` keys: `camera` (`f`, `cx`, `cy`, `dist`, `size`, `height`, `calibrated`), `gyro_up` (unit
vector pointing up, in the gyro's axes), `gyro_zero` (reading at rest, rad/s), `video`, `start`, `ref`,
`mono_start` and `wall_start`. From the iPhone app also `heading` (the car's, captured before recording,
degrees from true north) and `heading_accuracy`.

## Evaluation

`eval/evaluate.py` scores the drive sets listed in `eval/splits.py`. Data is read from
`~/visualcarnav-data`, or from the folder in `CARNAV_DATA`.

```
.venv/bin/python eval/evaluate.py dev
```

## Privacy

Recordings show where you have been, and other people. `.gitignore` excludes them; keep them out of
public places.

## Data

Road data © OpenStreetMap contributors (ODbL). Evaluation uses comma2k19, KITTI, Boreas and PIE, each
under its own licence.
