"""Measure Cov10 on every saved 10-update checkpoint through the requested budget."""

import argparse
from pathlib import Path
import tempfile
from types import SimpleNamespace

from checkpoint import evaluate, load, save
from saved_views import ready_views, select_views


def series(rows):
    """Keep raw values for differencing. Never assume monotone reconstruction."""
    keys = ("scene", "mode", "seed", "reference_sha256", "registration_sha256")
    info = {k: rows[0][k] for k in keys}
    measurements = []
    for row in rows:
        if any(row[k] != info[k] for k in keys):
            raise ValueError("Mixed scenes, planners, seeds or geometry references")
        value = row["cov10_pct"]
        previous = measurements[-1] if measurements else None
        if not 0 <= value <= 100 or row["O"] <= (previous["O"] if previous else 0):
            raise ValueError("Invalid coverage or checkpoint order")
        measurements.append(
            dict(
                O=row["O"],
                model_sha256=row["model_sha256"],
                cov10_pct=value,
                delta_pp=value - previous["cov10_pct"] if previous else None,
            )
        )
    return dict(**info, views=rows[-1]["O"], measurements=measurements)


def collect(args):
    if args.output.exists():
        raise FileExistsError(f"Choose a new JSON output file: {args.output}")
    registration = args.test_views or args.reference_root / "reference.json"
    if not registration.is_file():
        raise ValueError("Pass --test-views for an existing cache or run build_reference.py first")
    checkpoints = args.run / "checkpoints"
    anchors = sorted(n for n in ready_views(args.run) if n <= args.views)
    if args.views not in anchors:
        raise ValueError(f"Missing final checkpoint O{args.views}")
    timeline = load(checkpoints / f"O{args.views:04d}/TIMELINE.json")
    rows = []
    for n in anchors:
        if load(checkpoints / f"O{n:04d}/TIMELINE.json") != timeline[:n]:
            raise ValueError(f"O{n} belongs to a different sequence")
        with tempfile.TemporaryDirectory() as tmp:
            row = evaluate(
                SimpleNamespace(
                    run=args.run,
                    views=n,
                    reference_root=args.reference_root,
                    test_views=registration,
                    output=Path(tmp),
                    geometry_only=True,
                    keep_mesh=False,
                    gpu_memory_fraction=args.gpu_memory_fraction,
                )
            )
        rows.append(row)
        print(f"O{n:04d}  Cov10 {row['cov10_pct']:.2f}%", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save(args.output, series(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("run", "reference-root", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument(
        "--test-views", type=Path, help="Registered split for an existing reference"
    )
    parser.add_argument("--views", type=int, help="Saved capture count (default: latest checkpoint)")
    parser.add_argument("--gpu-memory-fraction", type=float, default=1.0)
    args = parser.parse_args()
    try:
        args.views = select_views(args.run, args.views)
    except ValueError as error:
        parser.error(str(error))
    if not 0 < args.gpu_memory_fraction <= 1:
        parser.error("Expected positive views and a GPU memory fraction in (0,1]")
    collect(args)
