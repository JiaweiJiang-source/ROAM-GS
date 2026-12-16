#!/usr/bin/env bash
# HSSD and HM3D shortcut. Override the 300-capture example with --views.
set -euo pipefail
usage() {
    echo "Usage: bash scripts/o300.sh ID [DATA_ROOT] NEW_OUTPUT [--views N] [--gpu-memory-fraction F] [--check-data]" >&2
    exit 2
}
[[ $# -ge 2 && $1 != -* && $2 != -* ]] || usage
scene=$1
shift
if [[ "$scene" == replica-* ]]; then
    echo "For Replica, use run.py with the registered capture budget." >&2
    exit 2
fi
options=(--seed 23)
views=300
# Support existing callers that supply a dataset root before the output directory.
if [[ $# -ge 2 && $2 != -* ]]; then
    options+=(--data-root "$1")
    shift
fi
destination=$1
shift
while [[ $# -gt 0 ]]; do
    case "$1" in
        --views)
            [[ $# -ge 2 ]] || usage
            views=$2
            shift 2
            ;;
        --gpu-memory-fraction)
            [[ $# -ge 2 ]] || usage
            options+=("$1" "$2")
            shift 2
            ;;
        --check-data)
            options+=("$1")
            shift
            ;;
        *) usage ;;
    esac
done
exec python3 "$(dirname "$0")/../run.py" --scene "$scene" --output "$destination" \
    --views "$views" "${options[@]}"
