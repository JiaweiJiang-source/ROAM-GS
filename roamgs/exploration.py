"""Online estimates of the opportunity to see new space from a candidate view."""

import numpy as np
from numba import njit
from scipy.ndimage import maximum_filter


class MissingReturns:
    """Track unavailable depth separately from free space and occupancy.

    The projected voxels only affect the value of *future* views. Repeatedly
    looking through a hole in a scan should not keep earning frontier credit.
    """

    def __init__(self, shape):
        self.attempts = np.zeros(shape, dtype=np.uint8)

    def update(self, centers, pose, k, missing, unseen):
        if not missing.any():
            return
        ids = np.flatnonzero(unseen)
        camera = (centers[ids] - pose[:3, 3]) @ pose[:3, :3]
        z = camera[:, 2]
        valid = (z >= 0.1) & (z <= 5.0)
        xy = camera[valid, :2] / z[valid, None] * np.diag(k)[:2] + k[:2, 2]
        inside = ((xy >= 0) & (xy < 1)).all(1)
        u, v = (xy[inside] * np.asarray(missing.shape[::-1])).astype(int).T
        missed = ids[valid][inside][missing[v, u]]
        counts = self.attempts.ravel()
        counts[missed] = np.minimum(6, counts[missed] + 1)

    def weights(self, points, origin, size, unseen):
        cells = np.floor((points - origin) / size).astype(int)
        nearby = maximum_filter(self.attempts * unseen, size=3, mode="constant")
        trials = nearby[tuple(np.clip(cells, 0, np.asarray(unseen.shape) - 1).T)]
        return 1.0 / (1.0 + 2.0 * trials)


@njit(cache=True)
def ray_opportunity(pose, rays, origin, size, occupancy, delta):
    """Estimate image area looking into unobserved space inside the sensor range.

    Only the current map is available. A ray ends at the first occupied cell.
    Credit up to four consecutive unseen samples, so a single thin gap in the
    mapped wall is worth less than a doorway. No ray makes a voxel traversable.
    """
    nx, ny, nz = occupancy.shape
    total = 0.0
    for i in range(len(rays)):
        u, v = rays[i]
        dx = (pose[0, 0] * u + pose[0, 1] * v + pose[0, 2]) / size[0]
        dy = (pose[1, 0] * u + pose[1, 1] * v + pose[1, 2]) / size[1]
        dz = (pose[2, 0] * u + pose[2, 1] * v + pose[2, 2]) / size[2]
        x0 = (pose[0, 3] - origin[0]) / size[0]
        y0 = (pose[1, 3] - origin[1]) / size[1]
        z0 = (pose[2, 3] - origin[2]) / size[2]
        count = 0
        for j in range(1, 1 + int(5.0 / delta)):
            t = j * delta
            x = int(np.floor(x0 + t * dx))
            y = int(np.floor(y0 + t * dy))
            z = int(np.floor(z0 + t * dz))
            if not (0 <= x < nx and 0 <= y < ny and 0 <= z < nz):
                break
            state = occupancy[x, y, z]
            if state < -1:
                if not count:
                    total -= 0.4
                break
            if state < 0 or (state == 0 and count):
                break
            if state > 0:
                count += 1
                total += 0.25 * min(1.0, t / 1.5) / (state * state)
                if count == 4:
                    break
    return total / len(rays)


class Exploration:
    """One immutable grid and cache per decision, with normalized camera intrinsics."""

    def __init__(self, origin, size, k, occupied, unseen, attempts):
        self.origin = origin
        self.size = size
        self.grid = np.where(occupied, -1, unseen.astype(np.int8)).astype(np.int8)
        self.grid[unseen & (attempts == 1)] = 2
        self.grid[unseen & (attempts >= 2)] = -2
        a = (np.arange(12) + 0.5) / 12
        u, v = np.meshgrid((a - k[0, 2]) / k[0, 0], (a - k[1, 2]) / k[1, 1])
        self.rays = np.column_stack((u.ravel(), v.ravel()))
        self.cache = {}

    def __call__(self, pose):
        pose = np.ascontiguousarray(pose, dtype=np.float32)
        key = pose.tobytes()
        if key not in self.cache:
            self.cache[key] = ray_opportunity(
                pose, self.rays, self.origin, self.size, self.grid, float(self.size.min() * 0.6)
            )
        return self.cache[key]

    def look_around(self, position, make_pose, pitches):
        """Offer a few useful turns at the current position, subject to full path checks."""
        choices = [make_pose(position, yaw, pitch) for yaw in range(0, 360, 45) for pitch in pitches]
        return [m for m in sorted(choices, key=self, reverse=True)[:4] if self(m) > 0.06]

    def bonus(self, endpoint, goal, remaining, novelty):
        # The goal contributes only potential unseen area beyond the captured view.
        view = self(endpoint)
        extra = max(0.0, self(goal) - max(0.0, view)) * novelty / (1.0 + remaining / 6.0)
        return 1.7 * view + 1.1 * extra
