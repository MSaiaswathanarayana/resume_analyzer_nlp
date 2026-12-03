#!/bin/sh
cd "$(dirname "$0")"
PY=$(command -v python3 || command -v python)
echo "=== Installing requirements (first run takes a few minutes) ==="
$PY -m pip install -r requirements.txt
echo "=== Installing photo-reading support (optional) ==="
$PY -m pip install -r requirements-ocr.txt || echo "Photo reading could not be installed. Everything else will still work."
echo "=== Starting the website: open http://127.0.0.1:5000 ==="
$PY app/app.py
