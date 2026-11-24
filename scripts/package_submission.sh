#!/usr/bin/env bash
# Build and validate the submission zip.
#
#   bash scripts/package_submission.sh
#
# Output: dist/workload-mapper-submission.zip
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIST="$ROOT/dist"
ZIP="$DIST/workload-mapper-submission.zip"
STAGE="$(mktemp -d)"
SMOKE="$(mktemp -d)"
trap 'rm -rf "$STAGE" "$SMOKE"' EXIT

DEST="$STAGE/workload-mapper"
mkdir -p "$DEST"

echo "==> Checking report"
if command -v typst >/dev/null 2>&1 && [[ -f "$ROOT/results/summary.json" ]]; then
  (cd "$ROOT" && typst compile --root "$ROOT" report/report.typ report/report.pdf)
  echo "Rebuilt report/report.pdf with typst"
elif [[ ! -f "$ROOT/report/report.pdf" ]]; then
  echo "error: report/report.pdf is missing and typst is unavailable" >&2
  exit 1
fi

echo "==> Staging files in $DEST"

# Top-level project files
for file in README.md LICENSE Makefile pyproject.toml uv.lock requirements.txt .python-version .gitignore; do
  if [[ -f "$ROOT/$file" ]]; then
    cp "$ROOT/$file" "$DEST/"
  else
    echo "warning: $file is missing" >&2
  fi
done

# Python package, scripts, tests, report, results, checkpoint
for dir in src scripts tests report results checkpoints; do
  mkdir -p "$DEST/$dir"
  rsync -a \
    --exclude '__pycache__' \
    --exclude '*.pyc' \
    --exclude '.pytest_cache' \
    "$ROOT/$dir/" "$DEST/$dir/"
done

# Sample dataset (small, needed by the tests and CLI).  Preview PNGs are
# palette-compressed in the archive only; the source files stay untouched.
rsync -a "$ROOT/Sample_dataset/" "$DEST/Sample_dataset/"

compress_previews() {
  if command -v magick >/dev/null 2>&1; then
    find "$DEST/Sample_dataset" -name '*.png' -exec \
      magick {} -colors 256 -strip -define png:compression-level=9 {} \;
    return 0
  fi
  if command -v python3 >/dev/null 2>&1 && python3 -c 'import PIL' >/dev/null 2>&1; then
    python3 - "$DEST/Sample_dataset" <<'PY'
import sys
from pathlib import Path
from PIL import Image
for path in Path(sys.argv[1]).rglob("*.png"):
    image = Image.open(path).convert("RGB")
    image.quantize(colors=256, dither=Image.Dither.NONE).save(
        path, optimize=True, compress_level=9
    )
PY
    return 0
  fi
  return 1
}
if compress_previews; then
  echo "Palette-compressed dataset preview PNGs (zip only)"
else
  # Guarantee a small archive on machines without ImageMagick/Pillow: keep
  # every 2D floorplan preview and omit only the 3D preview images.
  find "$DEST/Sample_dataset/3D_floorplans" -name '*.png' -delete 2>/dev/null || true
  echo "note: omitted 3D preview PNGs (install ImageMagick or Pillow to keep them)"
fi

# HotSpot sources + prebuilt binaries, without git internals or build objects
mkdir -p "$DEST/extern/HotSpot"
rsync -a \
  --exclude '.git' \
  --exclude '*.o' \
  --exclude '*.d' \
  --exclude '*.a.tmp' \
  --exclude 'examples/*.pdf' \
  "$ROOT/extern/HotSpot/" "$DEST/extern/HotSpot/"

# Drop transient quick-run artifacts from the package
rm -f "$DEST/results/quick_results.csv" "$DEST/results/quick_summary.json"

chmod +x "$DEST/scripts/"*.py "$DEST/scripts/"*.sh 2>/dev/null || true

echo "==> Creating $ZIP"
mkdir -p "$DIST"
rm -f "$ZIP"
if command -v 7z >/dev/null 2>&1; then
  # 7-Zip's Deflate encoder is a little stronger than Info-ZIP at -9 while
  # keeping the archive a standard, universally readable ZIP.
  (cd "$STAGE" && 7z a -tzip -mm=Deflate -mx=9 -bso0 -bsp0 "$ZIP" workload-mapper)
else
  (cd "$STAGE" && zip -qr -9 "$ZIP" workload-mapper)
fi

echo "==> Checking required contents"
ZIP_LIST="$(unzip -Z1 "$ZIP")"
missing=0
required=(
  "workload-mapper/README.md"
  "workload-mapper/LICENSE"
  "workload-mapper/Makefile"
  "workload-mapper/pyproject.toml"
  "workload-mapper/requirements.txt"
  "workload-mapper/src/workload_mapper/__init__.py"
  "workload-mapper/scripts/predict.py"
  "workload-mapper/scripts/evaluate.py"
  "workload-mapper/scripts/train.py"
  "workload-mapper/scripts/summarize_results.py"
  "workload-mapper/tests/test_floorplan.py"
  "workload-mapper/tests/test_thermal_integration.py"
  "workload-mapper/tests/test_results.py"
  "workload-mapper/report/report.pdf"
  "workload-mapper/report/report.typ"
  "workload-mapper/report/README.md"
  "workload-mapper/results/all_test_results.csv"
  "workload-mapper/results/summary.json"
  "workload-mapper/checkpoints/best_hotspot_mapper.pt"
  "workload-mapper/Sample_dataset/2D_floorplans/Style_1/fp_001/fp_001.lcf"
  "workload-mapper/extern/HotSpot/hotspot"
  "workload-mapper/extern/HotSpot/flp.c"
)
for file in "${required[@]}"; do
  if ! grep -qx "$file" <<< "$ZIP_LIST"; then
    echo "missing: $file" >&2
    missing=1
  fi
done
if [[ "$missing" -ne 0 ]]; then
  echo "Submission zip is incomplete." >&2
  exit 1
fi

echo "==> Extracting and running the test suite from the zip"
unzip -q "$ZIP" -d "$SMOKE"
if [[ -x "$ROOT/.venv/bin/python" ]]; then
  PYTHON="$ROOT/.venv/bin/python"
else
  PYTHON="$(command -v python3)"
fi
(
  cd "$SMOKE/workload-mapper"
  PYTHONPATH=src "$PYTHON" -m pytest -q tests
)

echo "==> Manifest"
MANIFEST="$DIST/manifest.txt"
unzip -Z1 "$ZIP" > "$MANIFEST"
echo "Wrote $MANIFEST"

SIZE="$(du -h "$ZIP" | cut -f1)"
SHA="$(sha256sum "$ZIP" | cut -d' ' -f1)"
echo
echo "Submission zip ready: $ZIP"
echo "  size:   $SIZE"
echo "  sha256: $SHA"
