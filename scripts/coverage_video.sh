#!/usr/bin/env bash
# Export an orbiting cutaway with measured surface coverage after collection.
set -euo pipefail
if [[ $# -lt 2 ]]; then
    echo "Usage: bash scripts/coverage_video.sh RUN NEW_DIRECTORY [replay camera options]" >&2
    exit 2
fi
run=$1
dest=$2
shift 2
tools="$(cd "$(dirname "$0")/../evaluation" && pwd)"
fraction=${GPU_FRACTION:-1}
ref=${REFERENCE_ROOT:-"$dest/reference"}
registration=()
if [[ -n "${SPLIT:-}" ]]; then
    if [[ -z "${REFERENCE_ROOT:-}" ]]; then
        echo "Set REFERENCE_ROOT to the cache matching SPLIT" >&2
        exit 2
    fi
    registration=(--test-views "$SPLIT")
fi
if [[ -e "$dest" ]]; then
    echo "Choose a new output directory. Existing files are preserved." >&2
    exit 2
fi
endpoint=("$run")
if [[ -n "${VIEWS:-}" ]]; then endpoint+=(--views "$VIEWS"); fi
views=$(python "$tools/saved_views.py" "${endpoint[@]}")

if [[ -z "${REFERENCE_ROOT:-}" ]]; then
    python "$tools/build_reference.py" --run "$run" --output "$ref"
fi
python "$tools/coverage_series.py" --run "$run" --views "$views" --reference-root "$ref" \
    "${registration[@]}" --gpu-memory-fraction "$fraction" --output "$dest/coverage.json"
python "$tools/replay.py" --run "$run" --views "$views" --width 1600 --fps 30 \
    --hold 3 --clean --gpu-memory-fraction "$fraction" "$@" --output "$dest/clean.mp4"
python "$tools/coverage_video.py" --clips "$dest/clean.mp4" --coverage "$dest/coverage.json" \
    --output "$dest/replay.mp4"
