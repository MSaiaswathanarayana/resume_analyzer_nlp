#!/bin/sh
cd "$(dirname "$0")"
PY=$(command -v python3 || command -v python)
$PY -m pip install -r requirements-ocr.txt
echo "Optional: install the Tesseract program as well:"
echo "  macOS:  brew install tesseract"
echo "  Ubuntu: sudo apt install tesseract-ocr"
