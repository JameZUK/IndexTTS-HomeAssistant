#!/usr/bin/env bash
# Install indextts-api as a systemd service on a host that already has index-tts.
#
#   sudo ./deploy/install.sh
#
# Settings (environment):
#   SERVICE_USER   who the service runs as        default: the user who ran sudo
#   INDEX_TTS_DIR  the index-tts checkout         default: ~SERVICE_USER/index-tts
#   PORT           where the API listens          default: 8021
# Voices, cache and clips go in ~SERVICE_USER/indextts-{voices,cache,clips}; edit the
# installed unit to move them.
set -euo pipefail

[ "$(id -u)" = 0 ] || { echo "run with sudo: it installs a systemd unit" >&2; exit 1; }

SERVICE=indextts-api
SERVICE_USER=${SERVICE_USER:-${SUDO_USER:-$(id -un)}}
SERVICE_HOME=$(getent passwd "$SERVICE_USER" | cut -d: -f6)
SERVICE_GROUP=$(id -gn "$SERVICE_USER")
INDEX_TTS_DIR=${INDEX_TTS_DIR:-$SERVICE_HOME/index-tts}
PORT=${PORT:-8021}
HERE=$(cd "$(dirname "$0")/.." && pwd)

[ -x "$INDEX_TTS_DIR/.venv/bin/python" ] || {
  echo "no venv at $INDEX_TTS_DIR/.venv -- run 'uv sync' in the index-tts checkout first" >&2
  exit 1; }

echo "== installing API deps into the index-tts venv"
DEPS="fastapi==0.120.4 uvicorn==0.38.0 python-multipart==0.0.20"
# A uv-created venv has no pip in it, so prefer uv and fall back to pip.
UV=$(command -v uv || echo "$SERVICE_HOME/.local/bin/uv")
if [ -x "$UV" ]; then
  # shellcheck disable=SC2086
  "$UV" pip install --python "$INDEX_TTS_DIR/.venv/bin/python" --quiet $DEPS
elif "$INDEX_TTS_DIR/.venv/bin/python" -m pip --version >/dev/null 2>&1; then
  # shellcheck disable=SC2086
  "$INDEX_TTS_DIR/.venv/bin/python" -m pip install --quiet $DEPS
else
  echo "neither uv nor pip is available for $INDEX_TTS_DIR/.venv" >&2
  exit 1
fi

echo "== deploying package to $INDEX_TTS_DIR"
# The service imports both this package and indextts, so it lives beside the model code.
rm -rf "$INDEX_TTS_DIR/indextts_api"
cp -r "$HERE/src/indextts_api" "$INDEX_TTS_DIR/indextts_api"

echo "== installing unit (user $SERVICE_USER, port $PORT)"
sed -e "s|@USER@|$SERVICE_USER|g" -e "s|@GROUP@|$SERVICE_GROUP|g" \
    -e "s|@HOME@|$SERVICE_HOME|g" -e "s|@INDEX_TTS_DIR@|$INDEX_TTS_DIR|g" \
    -e "s|@PORT@|$PORT|g" "$HERE/deploy/$SERVICE.service" > "/etc/systemd/system/$SERVICE.service"
chmod 644 "/etc/systemd/system/$SERVICE.service"
systemctl daemon-reload
systemctl enable "$SERVICE"
# `enable --now` only *starts* a stopped unit, so on a redeploy it silently leaves the
# previous code running. Restart unconditionally.
systemctl restart "$SERVICE"

echo "== waiting for the model to load (can take 45 s)"
for _ in $(seq 1 100); do
  if [ "$(curl -s -o /dev/null -w '%{http_code}' -m 5 "http://127.0.0.1:$PORT/health")" = 200 ]; then
    echo "ready"; curl -s "http://127.0.0.1:$PORT/health"; echo; exit 0
  fi
  sleep 3
done
echo "did not become ready in time; check: journalctl -u $SERVICE -n 50" >&2
exit 1
