"""Compare spatial retracing at matched, measured surface coverage thresholds."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from trajectory import route_overlap


def classify_path(xyz, spacing=0.1, radius=0.4, exclusion=2.0, min_turn=120.0):
    """Separate crossings from roughly opposite motion using local 3-D tangents."""
    length, points, nearby = route_overlap(xyz, spacing, radius, exclusion)
    opposite = np.zeros_like(nearby)
    if not nearby.any():
        return length, points, nearby, opposite
    # For the distance sampled around each midpoint, use its actual segment
    # direction on the executed polyline. Ignore zero-length camera rotations.
    delta = np.diff(xyz, axis=0)
    segment_m = np.linalg.norm(delta, axis=1)
    moving = segment_m > 1e-9
    ends = np.cumsum(segment_m[moving])
    pos = (np.arange(len(points)) + 0.5) * length / len(points)
    ids = np.searchsorted(ends, pos, side="right").clip(max=len(ends) - 1)
    direction = (delta[moving] / segment_m[moving, None])[ids]
    tree = cKDTree(points)
    limit = np.cos(np.deg2rad(min_turn))
    for i in np.flatnonzero(nearby):
        j = np.asarray(tree.query_ball_point(points[i], radius), dtype=int)
        j = j[pos[i] - pos[j] > exclusion + 1e-9]
        opposite[i] = np.any(direction[j] @ direction[i] <= limit + 1e-12)
    return length, points, nearby, opposite


def distances(xyz):
    length, _, close, reverse = classify_path(xyz)
    repeated = float(close.mean()) if len(close) else 0.0
    backward = float(reverse.mean()) if len(reverse) else 0.0
    return dict(
        path_m=length,
        repeated_m=repeated * length,
        repeat_pct=100 * repeated,
        reverse_m=backward * length,
        reverse_pct=100 * backward,
    )


def coverage_intervals(xyz, ends, crossings, targets):
    """Measure each interval against the full previous path, including earlier rooms."""
    intervals = []
    previous = dict(O=0, path_m=0.0, cov10_pct=0.0, wall_seconds=0.0)
    low = 0
    for high in sorted(set(targets)):
        current = crossings.get(high)
        if current is None:
            break
        n = current["O"]
        if n > previous["O"]:
            length, _, close, backward = classify_path(xyz[: ends[n - 1] + 1])
            lo = previous["path_m"]
            distance = length - lo
            # Split any sampling interval straddling the previous checkpoint
            # in proportion to the distance on each side of that checkpoint.
            weights = np.diff(np.maximum(np.linspace(0, length, len(close) + 1), lo))
            gain = current["cov10_pct"] - previous["cov10_pct"]
            intervals.append(
                dict(
                    target_from=low,
                    target_to=high,
                    start_O=previous["O"],
                    end_O=n,
                    cov10_gain_pp=gain,
                    path_m=distance,
                    repeated_m=float(weights[close].sum()),
                    reverse_m=float(weights[backward].sum()),
                    meters_per_point=distance / gain if gain > 0 else None,
                    seconds=current["wall_seconds"] - previous["wall_seconds"],
                )
            )
        else:
            # Two targets crossed in a single sample, so keep that interval intact.
            intervals[-1]["target_to"] = high
        low, previous = high, current
    return intervals


def by_coverage(xyz, ends, summaries, targets):
    """Use first measured crossings. Do not interpolate or assume monotonic coverage."""
    if not summaries:
        raise ValueError("No checkpoint summaries were provided")
    if len({(s["scene"], s["seed"], s["mode"], s["reference_sha256"]) for s in summaries}) != 1:
        raise ValueError("Use a single scene, seed, mode and reference")
    if len({s["O"] for s in summaries}) != len(summaries):
        raise ValueError("Duplicate observation counts")
    rows = []
    crossings = {}
    for s in sorted(summaries, key=lambda r: r["O"]):
        n = s["O"]
        if not 1 <= n <= len(ends) or s["U"] != 10 * n or not 0 <= s["cov10_pct"] <= 100:
            raise ValueError(f"Invalid checkpoint at {n}")
        stats = distances(xyz[: ends[n - 1] + 1])
        if abs(stats["path_m"] - s["path_m"]) > 0.001:
            raise ValueError(f"Checkpoint and path disagree at O={n}")
        row = dict(O=n, cov10_pct=s["cov10_pct"], wall_seconds=s["wall_seconds"], **stats)
        for target in targets:
            if target not in crossings and row["cov10_pct"] >= target:
                crossings[target] = dict(previous_O=rows[-1]["O"] if rows else 0, **row)
        rows.append(row)
    return dict(
        scene=summaries[0]["scene"],
        mode=summaries[0]["mode"],
        seed=summaries[0]["seed"],
        first_measured={str(t): crossings.get(t) for t in targets},
        intervals=coverage_intervals(xyz, ends, crossings, targets),
        checkpoints=rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=Path, required=True, help="NPZ from trajectory.py --save-path")
    parser.add_argument("--summaries", type=Path, nargs="+", required=True)
    parser.add_argument("--targets", type=float, nargs="+", default=[80, 90, 95])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not all(0 < t <= 100 for t in args.targets):
        parser.error("Targets must be percentages in (0, 100]")
    results = [json.loads(f.read_text()) for f in args.summaries]
    with np.load(args.path, allow_pickle=False) as data:
        report = by_coverage(data["xyz"], data["ends"], results, args.targets)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(json.dumps(report["first_measured"], indent=2))


if __name__ == "__main__":
    main()
