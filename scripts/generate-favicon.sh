#!/bin/bash
# generate-favicon.sh — Convert an SVG logo to a 180x180 PNG favicon for Next.js
#
# Usage: ./scripts/generate-favicon.sh <svg-path> [output-path]
# Example: ./scripts/generate-favicon.sh public/sorqua-logo.svg src/app/icon.png
#
# Requires: Python 3 with cairosvg (pip install cairosvg)
# WARNING: Do NOT use icon.svg in src/app/ — Next.js App Router hangs on SVG favicons.

set -euo pipefail

SVG_PATH="${1:?Usage: $0 <svg-path> [output-path]}"
OUTPUT_PATH="${2:-src/app/icon.png}"
VENV="${PYTHON_VENV:-$HOME/ml_venv}"

if [ ! -f "$SVG_PATH" ]; then
  echo "Error: SVG file not found: $SVG_PATH"
  exit 1
fi

# Activate venv if it exists
if [ -d "$VENV" ]; then
  source "$VENV/bin/activate"
fi

# Ensure cairosvg is available
python3 -c "import cairosvg" 2>/dev/null || {
  echo "Installing cairosvg..."
  pip install cairosvg
}

python3 -c "
from cairosvg import svg2png
svg2png(url='$SVG_PATH', write_to='$OUTPUT_PATH', output_width=180, output_height=180)
print('Generated: $OUTPUT_PATH (180x180 PNG)')
"

# Remove any SVG icon that might cause Next.js to hang
SVG_ICON="$(dirname "$OUTPUT_PATH")/icon.svg"
if [ -f "$SVG_ICON" ]; then
  rm "$SVG_ICON"
  echo "Removed $SVG_ICON (Next.js App Router does not support SVG favicons)"
fi
