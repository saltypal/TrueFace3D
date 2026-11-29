#!/usr/bin/env bash
# Double-click (or run) to start the 3D viewer and open the list of saved scenes in the browser.
cd "$(dirname "$0")/.." && exec .venv-linux/bin/python prepared_for_demo/serve.py
