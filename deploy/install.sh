#!/bin/bash
# Run ON THE PI (Raspberry Pi OS Lite 64-bit, Trixie), at home with internet, before turning the
# read-only overlay on:
#     sudo ~/visualcarnav/deploy/install.sh [WHEEL_DIR]
# WHEEL_DIR is the folder of aarch64 wheels with pins.txt (default ~/wheels-aarch64).
# Safe to run again after copying new code. NOT TESTED ON A PI.
set -euo pipefail

if ! grep -qa "Raspberry Pi" /proc/device-tree/model 2>/dev/null; then
    echo "this is not a Raspberry Pi: refusing to change the system" >&2
    exit 1
fi
[ "$(id -u)" = 0 ] || { echo "run with sudo" >&2; exit 1; }
if findmnt -n -o FSTYPE / | grep -q overlay; then
    echo "the read-only overlay is on; changes would vanish. Turn it off first:" >&2
    echo "  sudo raspi-config nonint do_overlayfs 1 && sudo reboot" >&2
    exit 1
fi

SRC=$(cd "$(dirname "$0")/.." && pwd)
USER_NAME=${SUDO_USER:-nav}
HOME_DIR=$(getent passwd "$USER_NAME" | cut -d: -f6)
WHEELS=${1:-$HOME_DIR/wheels-aarch64}

echo "== packages"
apt-get update
apt-get install -y --no-install-recommends usbmuxd python3-venv python3-picamera2 rpicam-apps-lite \
    v4l-utils i2c-tools python3-serial python3-smbus2 overlayroot

echo "== program to /opt/nav"
mkdir -p /opt/nav
if [ "$SRC" != /opt/nav ]; then
    for d in carnav tools scripts deploy; do
        mkdir -p "/opt/nav/$d"
        cp -r "$SRC/$d/." "/opt/nav/$d/"
    done
    cp "$SRC/requirements.txt" /opt/nav/
fi

echo "== Python"
[ -x /opt/nav/venv/bin/python ] || python3 -m venv --system-site-packages /opt/nav/venv
if [ -f "$WHEELS/pins.txt" ]; then
    /opt/nav/venv/bin/pip install --no-index --no-deps --find-links "$WHEELS" -r "$WHEELS/pins.txt"
else
    echo "no $WHEELS/pins.txt: installing from the internet"
    /opt/nav/venv/bin/pip install -r /opt/nav/requirements.txt
fi
/opt/nav/venv/bin/python -c "import cv2, numpy, scipy, serial, smbus2, picamera2, pymobiledevice3"

echo "== I2C for the gyro"
raspi-config nonint do_i2c 0
CFG=/boot/firmware/config.txt
grep -q "i2c_arm_baudrate" "$CFG" || printf '\ndtparam=i2c_arm_baudrate=400000\n' >>"$CFG"
for g in video i2c dialout plugdev; do usermod -aG "$g" "$USER_NAME"; done
cp /opt/nav/deploy/99-carnav.rules /etc/udev/rules.d/
udevadm control --reload

echo "== data partition"
cp /opt/nav/deploy/data.mount /etc/systemd/system/
systemctl daemon-reload
if [ -e /dev/disk/by-label/navdata ]; then
    systemctl enable --now data.mount
else
    echo "WARNING: no partition labelled navdata. /data stays on the root partition and will be"
    echo "         LOST at every power cut once the overlay is on. See README.md."
fi
mkdir -p /data/nav/drives /data/nav/logs
[ -f /data/nav/nav.env ] || cp /opt/nav/deploy/nav.env.example /data/nav/nav.env
chown -R "$USER_NAME:" /data/nav

echo "== service"
sed "s/@USER@/$USER_NAME/" /opt/nav/deploy/carnav.service >/etc/systemd/system/carnav.service
systemctl daemon-reload
systemctl enable carnav.service

cat <<'MSG'

Done. Next (README.md):
  1. sudo reboot
  2. pair the phone, calibrate the camera, put camera.json and map.npz in /data/nav
  3. set MODE in /data/nav/nav.env, then: sudo systemctl restart carnav ; journalctl -u carnav -f
  4. only when all of that works:  sudo raspi-config nonint do_overlayfs 0 && sudo reboot
MSG
