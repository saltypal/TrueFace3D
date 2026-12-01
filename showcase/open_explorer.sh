#!/usr/bin/env bash
# Start the TrueFace3D explorer (the one viewer) on http://localhost:8765 and open it in the browser.
# Old scene links (index.html?m=data/...) keep working on the same port.
HERE="$(cd "$(dirname "$0")" && pwd)"
PY=/mnt/DataBunker/TrueFace3D/.venv-linux/bin/python
if ! ss -ltn 2>/dev/null | grep -q ":8765 "; then
  setsid nohup "$PY" "$HERE/explorer_server.py" > /mnt/DataBunker/logs/explorer.log 2>&1 < /dev/null &
  sleep 2
fi
xdg-open http://localhost:8765/ >/dev/null 2>&1 || echo "open http://localhost:8765/"
