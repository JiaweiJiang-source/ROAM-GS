"""Choose an export endpoint from the checkpoints written by the collector."""

import argparse
from pathlib import Path


def ready_views(run):
    """Ignore in-progress checkpoints, which do not yet have a READY marker."""
    counts = set()
    for marker in (run / "checkpoints").glob("O*/READY"):
        suffix = marker.parent.name[1:]
        if not marker.is_file() or not suffix.isdecimal():
            continue
        n = int(suffix)
        if n > 0 and suffix == f"{n:04d}":
            counts.add(n)
    return counts


def select_views(run, views=None, compare=None):
    if views is not None and views < 1:
        raise ValueError("Capture counts must be positive")
    common = ready_views(run)
    if compare is not None:
        common &= ready_views(compare)
    if not common:
        if compare is not None:
            raise ValueError(f"No shared ready checkpoint in {run} and {compare}")
        raise ValueError(f"No ready checkpoint in {run}/checkpoints")
    if views is None:
        return max(common)
    if views not in common:
        choices = ", ".join(map(str, sorted(common)))
        raise ValueError(f"O{views} is unavailable. Saved capture counts: {choices}")
    return views


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--views", type=int)
    args = parser.parse_args()
    try:
        print(select_views(args.run, args.views))
    except ValueError as error:
        parser.error(str(error))
