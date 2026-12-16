"""Local patch inspection from observed free space and previously executed poses."""

import numpy as np


class Inspection:
    """Prefer different sight lines to a patch without repeatedly crossing the room."""

    def __init__(self, history):
        h = np.asarray(history)
        self.xyz = h[:, :3, 3]
        self.forward = h[:, :3, 2]

    def fresh(self, poses):
        """Compare actual position and view direction, including in-place turns."""
        poses = np.asarray(poses)
        if not len(poses):
            return np.empty(0, bool)
        delta = poses[:, None, :3, 3] - self.xyz
        square = (delta * delta).sum(2)
        cos = poses[:, :3, 2] @ self.forward.T
        recent = (square[:, -40:] < 0.4**2) & (cos[:, -40:] > np.cos(np.deg2rad(30.0)))
        same = (square < 0.22**2) & (cos > np.cos(np.deg2rad(20.0)))
        return ~(same.any(1) | recent.any(1))

    def admissible(self, candidates):
        # Filter *before* mission eligibility and score masking. An exhausted
        # patch can then fall back to a different verified observation.
        keep = self.fresh([c["path"][-1] for c in candidates])
        if keep.any():
            return [c for c, k in zip(candidates, keep) if k]
        # A tight component might offer only familiar orientations.
        return candidates

    def nearby(self, region, position, safe, tree, make_pose, pitches):
        # Include a look from here and parallax from either side. These are
        # proposals only. Full visibility and route checks run in the caller.
        target = region["center"]
        ray = target - position
        d = np.linalg.norm(ray)
        if d > 4.5 or d < 0.05:
            return []
        tangent = np.array([-ray[1], ray[0], 0.0])
        norm = np.linalg.norm(tangent)
        tangent = tangent / norm if norm > 0.01 else np.array([1.0, 0.0, 0.0])
        base = target - ray * (np.clip(d, 1.1, 2.0) / d)
        locations = [
            position,
            base,
            base + 0.62 * tangent,
            base - 0.62 * tangent,
            base + np.array([0, 0, 0.55]),
            base - np.array([0, 0, 0.55]),
        ]
        _, idx = tree.query(locations)
        out = []
        for xyz in [position] + [safe[j] for j in dict.fromkeys(idx)]:
            if len(out) and np.linalg.norm(xyz - position) < 0.12:
                continue
            aim = target - xyz
            distance = np.linalg.norm(aim)
            if not 0.55 <= distance <= 2.5:
                continue
            yaw = np.degrees(np.arctan2(aim[1], aim[0]))
            pitch = np.degrees(np.arctan2(aim[2], np.linalg.norm(aim[:2])))
            chosen = min(pitches, key=lambda p: abs(pitch - p))
            if abs(chosen - pitch) <= 29.5:
                out.append(make_pose(xyz, yaw, chosen))
        return out

    def repair_cost(self, candidate, phase, mission, history, opportunity):
        """Spend travel on useful openings and on previously unobserved surfaces."""
        if mission["mode"] == "travel":
            return 0.0
        from route_cost import samples

        info = candidate.get("region_meta") or {}
        repair = info.get("region_kind") == "quality"
        pts, offsets, travel = samples(self.xyz[-1], candidate["path"])
        repeated = history.overlap(pts, offsets) * travel
        # Reduce the regularizer near promising openings. This estimate only
        # uses accepted depth, never a reference surface or a coverage score.
        opening = max(opportunity(candidate["goal"]), opportunity(candidate["path"][-1]))
        scale = 1.0 - 0.9 * np.clip(opening / 0.22, 0.0, 1.0)
        rate = 0.28 if repair and phase == "refine" else 0.11
        length = candidate["full_route_m"]
        # Keep a corridor available, but discourage choosing a new goal that
        # immediately turns around or makes a long loop through a known room.
        delta = candidate["path"][-1, :3, 3] - self.xyz[-1]
        prev = self.xyz[-1] - self.xyz[max(0, len(self.xyz) - 4)]
        cosine = np.dot(prev, delta) / max(0.1, np.linalg.norm(prev) * np.linalg.norm(delta))
        turn = max(0.0, -cosine - 0.35) * min(1.0, travel)
        return float(scale * (rate * min(length, 6.0) + min(0.90, 0.70 * repeated) + 0.24 * turn))
