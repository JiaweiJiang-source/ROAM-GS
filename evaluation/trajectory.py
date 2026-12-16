"""Measure path length, spatial retracing and camera revisits on a completed prefix."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

if __package__:
    from .saved_views import ready_views, select_views
else:
    from saved_views import ready_views, select_views


def route_overlap(xyz, spacing=0.1, radius=0.4, exclusion=2.0):
    """Sample equal 3-D arc intervals. Exclude the preceding 2 m at every query."""
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xyz, axis=0), axis=1))]
    keep = np.r_[True, np.diff(arc) > 1e-9]
    arc, xyz = arc[keep], xyz[keep]
    if not arc[-1]:
        return 0.0, np.empty((0, 3)), np.zeros(0, dtype=bool)
    n = int(np.ceil(arc[-1] / spacing))
    pos = (np.arange(n) + 0.5) * (arc[-1] / n)
    pts = np.column_stack([np.interp(pos, arc, col) for col in xyz.T])
    tree = cKDTree(pts)
    # The earliest neighbour suffices. Use bounded batches on densely retraced runs.
    hit = np.empty(n, dtype=bool)
    for i in range(0, n, 512):
        neighbours = tree.query_ball_point(pts[i : i + 512], r=radius)
        earliest = np.array([min(row) for row in neighbours])
        hit[i : i + len(earliest)] = pos[i : i + len(earliest)] - pos[earliest] > exclusion + 1e-9
    return float(arc[-1]), pts, hit


def decision_reader():
    """Skip the large per-candidate arrays of reference-mode JSON when msgspec is available."""
    try:
        import msgspec
    except ImportError:

        def read(path):
            data = json.loads(path.read_bytes())
            return data["executed_path"], data["all_segments_checked"], data["unselected_rgbd_queries"]

        return read

    class Movement(msgspec.Struct):
        executed_path: list
        all_segments_checked: bool
        unselected_rgbd_queries: int

    decoder = msgspec.json.Decoder(Movement)

    def read_selected(path):
        data = decoder.decode(path.read_bytes())
        return data.executed_path, data.all_segments_checked, data.unselected_rgbd_queries

    return read_selected


def read_trace(run, views):
    cp = run / "checkpoints" / f"O{views:04d}"
    rows = json.loads((cp / "TIMELINE.json").read_text())
    if len(rows) != views:
        raise ValueError("Incorrect timeline length")
    poses = np.asarray([r["world_c2w"] for r in rows])
    segments = [poses[0:1, :3, 3]]
    ends = [0]
    read = decision_reader()
    for i in range(1, views):
        route, checked, extra = read(run / "uav_decisions" / f"{i:04d}.json")
        path = np.asarray(route)
        if not checked or extra:
            raise ValueError(f"Unexpected path or sensor accounting at step {i}")
        if not np.allclose(path[-1], poses[i], atol=1e-5, rtol=0):
            raise ValueError(f"Executed path misses recorded camera at step {i}")
        segments.append(path[:, :3, 3])
        ends.append(ends[-1] + len(path))
    xyz = np.vstack(segments)
    distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xyz, axis=0), axis=1))]
    if not np.allclose(distance[ends], [r["path_m"] for r in rows], atol=1e-3, rtol=0):
        raise ValueError("Recorded distance disagrees with executed 3-D polylines")
    return poses, xyz, ends


def describe(poses, xyz):
    length, _, hit = route_overlap(xyz)
    recent = 0
    for i, p in enumerate(poses):
        window = poses[max(0, i - 40) : i]
        close = np.linalg.norm(window[:, :3, 3] - p[:3, 3], axis=1) < 0.4
        similar = (window[:, :3, 2] @ p[:3, 2]) > np.cos(np.deg2rad(30.0))
        recent += int(np.any(close & similar))
    translation = np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1)
    orientation = np.linalg.norm(np.diff(poses[:, :3, :3], axis=0), axis=(1, 2))
    stationary = translation < 1e-5
    repeats = np.flatnonzero(stationary & (orientation < 1e-5)) + 2
    fraction = float(hit.mean()) if len(hit) else 0.0
    return dict(
        views=len(poses),
        path_m=length,
        repeated_m=length * fraction,
        repeat_pct=100 * fraction,
        similar_poses_last40=recent,
        similar_pose_pct=100 * recent / len(poses),
        stationary_steps=int(stationary.sum()),
        turns_in_place=int(stationary.sum()) - len(repeats),
        consecutive_same_pose=len(repeats),
        first_consecutive_same_pose=int(repeats[0]) if len(repeats) else None,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument(
        "--views", type=int, nargs="+",
        help="Capture counts to measure (default: O100, O300 and O500 when reached, plus the last checkpoint)",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--save-path", type=Path, help="Optional compressed arrays of poses, waypoints and prefix indices"
    )
    args = parser.parse_args()
    if args.views is None:
        try:
            last = select_views(args.run)
        except ValueError as error:
            parser.error(str(error))
        args.views = [n for n in (100, 300, 500) if n < last] + [last]
    if min(args.views) < 1:
        parser.error("Capture counts must be positive")
    # A longer checkpoint also contains the exact trajectory for every earlier capture.
    end = max(args.views)
    saved = min((n for n in ready_views(args.run) if n >= end), default=None)
    if saved is None:
        parser.error(f"No ready checkpoint covers the requested prefix O{end}")
    poses, xyz, ends = read_trace(args.run, saved)
    poses, ends = poses[:end], ends[:end]
    xyz = xyz[: ends[-1] + 1]
    rows = [describe(poses[:n], xyz[: ends[n - 1] + 1]) for n in sorted(set(args.views))]
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x") as f:
        json.dump(rows, f, indent=2, allow_nan=False)
    if args.save_path:
        args.save_path.parent.mkdir(exist_ok=True, parents=True)
        with args.save_path.open("xb") as f:
            np.savez_compressed(f, poses=poses, xyz=xyz, ends=ends)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
