#!/bin/bash
# What carnav.service runs. MODE and the paths come from /data/nav/nav.env (writable even with the
# read-only root), so switching between recording and navigating needs no system change.
set -u -o pipefail

ENV_FILE=${CARNAV_ENV:-/data/nav/nav.env}
APP=${CARNAV_APP:-/opt/nav}
MODE=off
DATA=/data/nav
MAP=
NAV_ARGS=
REC_ARGS=
PHONE=yes
[ -f "$ENV_FILE" ] && . "$ENV_FILE"
MAP=${MAP:-$DATA/map.npz}
PY=$APP/venv/bin/python
RIG=()
[ -f "$DATA/camera.json" ] && RIG=(--rig "$DATA/camera.json")

case "$MODE" in
navigate)
    send() {
        if [ "$PHONE" = yes ]; then
            "$PY" "$APP/scripts/phone_location.py"
        else
            cat >/dev/null
        fi
    }
    # if the navigator dies, the sender sees end of input, gives the phone back its real GPS and
    # exits; systemd then starts both again
    "$PY" "$APP/tools/navigate.py" --map "$MAP" "${RIG[@]}" --state "$DATA/state.json" \
        --log-dir "$DATA/logs" $NAV_ARGS | send
    ;;
record)
    exec "$PY" "$APP/tools/record.py" "$DATA/drives" "${RIG[@]}" $REC_ARGS
    ;;
*)
    echo "MODE=$MODE in $ENV_FILE: doing nothing (set record or navigate)"
    exec sleep infinity
    ;;
esac
