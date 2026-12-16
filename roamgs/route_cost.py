"""Optional travel regularization based solely on previously executed 3-D paths."""

import numpy as np
from scipy.spatial import cKDTree

SPACING_M = 0.20
RADIUS_M = 0.40
IGNORE_M = 2.0


def samples(start, path):
    """Equal-length arc midpoints, ignoring pure camera rotations."""
    xyz = np.vstack((start, path[:, :3, 3])).astype(np.float64)
    arc = np.r_[0.0, np.linalg.norm(np.diff(xyz, axis=0), axis=1).cumsum()]
    keep = np.r_[True, np.diff(arc) > 1e-8]
    xyz, arc = xyz[keep], arc[keep]
    length = arc[-1]
    if length <= 1e-8:
        return xyz[:0], np.empty(0), 0.0
    n = int(np.ceil(length / SPACING_M))
    at = (np.arange(n) + 0.5) * (length / n)
    return np.column_stack([np.interp(at, arc, x) for x in xyz.T]), at, length


class RouteHistory:
    """Score retracing softly. A necessary corridor is always admissible."""

    def __init__(self, budget):
        self.budget = budget
        self.points = []
        self.arc = []
        self.length = 0.0
        self.tree = None

    def record(self, start, path):
        pts, offsets, length = samples(start, path)
        if not length:
            return
        self.points.extend(pts)
        self.arc.extend(self.length + offsets)
        self.length += length
        # Keep the last two metres out of the index to avoid treating ordinary
        # forward motion as a revisit. Test this short tail separately below.
        cut = np.searchsorted(self.arc, self.length - IGNORE_M)
        self.tree = cKDTree(self.points[:cut]) if cut else None

    def overlap(self, pts, offsets):
        if not len(pts):
            return 0.0
        n = 0
        hit = np.zeros(len(pts), dtype=bool)
        if self.tree is not None:
            n = self.tree.n
            hit = self.tree.query(pts, distance_upper_bound=RADIUS_M)[0] < RADIUS_M
        tail = self.points[n:]
        if tail:
            delta = pts[:, None, :] - np.asarray(tail)[None, :, :]
            past = self.length + offsets[:, None] - np.asarray(self.arc[n:]) > IGNORE_M
            hit |= (past & (np.sum(delta**2, axis=2) < RADIUS_M**2)).any(axis=1)
        return float(hit.mean())

    @staticmethod
    def new_goal_cost(length, endpoint, history, phase):
        factor = 0.065 if phase == "explore" else 0.12
        distance_cost = factor * min(7.0, length)
        # Turning in place for a different view is useful. Discourage capturing
        # the same view with neither translation nor a meaningful new direction.
        recent = np.asarray(history[-40:])
        duplicate = False
        if len(recent):
            close = np.linalg.norm(recent[:, :3, 3] - endpoint[:3, 3], axis=1) < 0.2
            facing = (recent[:, :3, 2] @ endpoint[:3, 2]) > np.cos(np.deg2rad(15.0))
            duplicate = (close & facing).any()
        return float(distance_cost + 0.45 * duplicate)

    def exploration_cost(self, start, path, revisit, mode):
        # Commitment to a goal may require recrossing a hallway. Charge only
        # when choosing another target, with a cap to keep distant rooms eligible.
        if mode == "travel":
            return 0.0
        pts, offsets, length = samples(start, path)
        repeated = length * self.overlap(pts, offsets)
        return float(0.05 * min(3.0, length) + 0.55 * revisit + min(0.42, 0.22 * repeated))

    def penalty(self, step, start, path, revisit, mode):
        # Preserve early exploration and commitments through shared doorways.
        # New late missions pay more for long retraced sections. Re-observing
        # the same place from a different direction remains possible.
        if mode == "travel" or step <= max(100, 0.4 * self.budget):
            return 0.0
        u = min(1.0, (step / self.budget - 0.4) / 0.35)
        ramp = u * u * (3.0 - 2.0 * u)
        pts, offsets, length = samples(start, path)
        repeated = length * self.overlap(pts, offsets)
        return float(ramp * (0.10 * length + 0.25 * revisit + min(1.2, 0.65 * repeated)))


def shorten(start, path, safe_segment, feasible, interpolate):
    """Remove bends only along verified observed-free lines of sight."""
    if len(path) < 2:
        return path
    xyz = np.vstack((start[:3, 3], path[:, :3, 3]))
    waypoints = []
    i = 0
    while i < len(path):
        j = len(path)
        while j > i + 1 and not safe_segment(xyz[i], xyz[j]):
            j -= 1
        waypoints.append(xyz[j])
        i = j
    if len(waypoints) == len(path):
        return path
    candidate = interpolate(start, path[-1], waypoints, step=SPACING_M)
    new_xyz = np.vstack((start[:3, 3], candidate[:, :3, 3]))
    old_length = np.linalg.norm(np.diff(xyz, axis=0), axis=1).sum()
    new_length = np.linalg.norm(np.diff(new_xyz, axis=0), axis=1).sum()
    if new_length + 1e-5 < old_length and np.array_equal(candidate[-1], path[-1]) and feasible(candidate):
        return candidate
    return path
