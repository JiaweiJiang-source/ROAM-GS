"""Check the visible neighbourhood before committing to a new room.

No room annotations are loaded. The local evidence is a subset of actual
surface observations, checked against the current occupancy map. A single
quality improvement need not mean that the other surfaces are complete.
"""

import numpy as np

from repair import Inspection


class RoomInspection(Inspection):
    """Include contextual views of a defect at the initial survey height."""

    def nearby(self, region, position, safe, tree, make_pose, pitches):
        options = super().nearby(region, position, safe, tree, make_pose, pitches)
        center = region["center"]
        xy = position[:2] - center[:2]
        d = np.linalg.norm(xy)
        if not 0.4 <= d <= 4.0 or 0 not in pitches:
            return options
        base = np.r_[center[:2] + xy * (np.clip(d, 1.35, 2.05) / d), self.xyz[0, 2]]
        side = np.r_[-xy[1], xy[0], 0.0] * (0.62 / d)
        _, idx = tree.query([base, base + side, base - side])
        wide = []
        for j in dict.fromkeys(idx):
            pos = safe[j]
            aim = center - pos
            if not 0.8 <= np.linalg.norm(aim) <= 2.5:
                continue
            if abs(aim[2]) > 0.52 * np.linalg.norm(aim[:2]):
                continue
            if any(np.linalg.norm(pos - p[:3, 3]) < 0.12 for p in options):
                continue
            wide.append(make_pose(pos, np.degrees(np.arctan2(aim[1], aim[0])), 0))
        return options + wide


class RoomCheck:
    """Re-rank checked endpoints. Allow one brief inspection before departure."""

    def __init__(self):
        self.last_hold = -100
        self.points = np.empty((0, 3))

    def prepare(self, items, cell_size, position, step):
        # The global 1024-cell sample gets sparse in large scenes. Keep a
        # separate bounded sample of nearby surfaces for the exit decision.
        if not items:
            self.points = np.empty((0, 3))
            return
        pts = (np.asarray([k for k, _ in items]) + 0.5) * cell_size
        delta = pts - position
        ids = np.flatnonzero(np.einsum("ij,ij->i", delta, delta) <= 3.8**2)
        ids = ids[np.linspace(0, len(ids) - 1, min(len(ids), 1280), dtype=int)]
        self.points = pts[ids]
        rows = [items[i][1] for i in ids]
        # Defects persist across different views, but a one-direction surface
        # merits extra credit only from a different viewing direction.
        self.defect = np.array([max(min(r["residual"] / 0.10, 1.0), r["missing"]) for r in rows])
        self.recent = np.array([step - r["last_seen"] <= 18 for r in rows])
        self.single = np.array([len(r["dirs"]) == 1 for r in rows], dtype=bool)
        self.first = np.array([r["dirs"][0] if r["dirs"] else [0, 0, 0] for r in rows])

    def support(self, pose, visible, k):
        """Return distinct occupied image tiles and their unresolved support."""
        hit, _ = visible(pose, self.points)
        ids = np.flatnonzero(hit)
        if not len(ids):
            return 0.0, 0.0
        rays = self.points[ids] - pose[:3, 3]
        dist = np.linalg.norm(rays, axis=1)
        cam = rays @ pose[:3, :3]
        uv = cam[:, :2] / cam[:, 2:] * np.diag(k)[:2] + k[:2, 2]
        x, y = np.clip((uv * 8).astype(int), 0, 7).T
        # One vote per tile. This avoids counting nearby surface density
        # as evidence for a broad view of the room.
        weight = np.clip((dist - 0.45) / 0.8, 0.0, 1.0)
        cosine = (-rays * self.first[ids]).sum(1) / np.maximum(dist, 1e-8)
        change = np.clip((0.94 - cosine) / 0.35, 0, 1)
        need = np.maximum(self.defect[ids] * (0.45 + 0.55 * change), self.single[ids] * change * 0.75)
        area = np.zeros(64)
        repair = np.zeros(64)
        np.maximum.at(area, 8 * y + x, weight)
        np.maximum.at(repair, 8 * y + x, weight * need * self.recent[ids])
        return float(area.mean()), float(repair.mean())

    def rank(
        self,
        candidates,
        eligible,
        scores,
        position,
        height,
        step,
        locked,
        opportunity,
        visible,
        k,
        stagnant,
    ):
        """Retain locked missions and strong openings. Never add an unchecked view."""
        best = max(eligible, key=scores.__getitem__)
        info = dict(initial=int(best), held=False, reason="locked")
        if locked or len(eligible) <= 1 or not len(self.points):
            return info
        views = {}
        choices = []
        for i in eligible:
            c = candidates[i]
            pose = c["path"][-1]
            f = pose[:3, 2]
            geo = c["full_route_m"]
            area, need = self.support(pose, visible, k)
            opening = max(0.0, opportunity(c["goal"]), opportunity(pose))
            level = max(0.0, 1.0 - abs(pose[2, 3] - height) / 1.1)
            context = (0.40 + 0.60 * level) * (1.0 - 0.70 * abs(f[2]))
            # Favour wider support at survey height while keeping tilted
            # observations for high and low defects. New openings take priority.
            bonus = (0.30 * area + 0.85 * need) * context
            bonus *= max(0.12, 1.0 - 4.0 * opening)
            if stagnant:
                bonus += 1.35 * min(0.45, opening)
            scores[i] += float(bonus)
            views[i] = (area, need, opening)
            if geo <= 1.05 and area >= 0.24 and need >= 0.060:
                choices.append(i)
        depart = max(eligible, key=scores.__getitem__)
        alt = max(choices, key=lambda j: scores[j] + views[j][1]) if choices else None
        area, need, opening = views[depart]
        info.update(
            proposed=int(depart),
            opening=opening,
            support=need,
            alternative=int(alt) if alt is not None else None,
            local_support=views[alt][1] if alt is not None else 0.0,
        )
        c = candidates[depart]
        move = np.linalg.norm(c["goal"][:3, 3] - position)
        if c["full_route_m"] < 1.55 and move < 1.40:
            info["reason"] = "local"
        elif opening >= 0.16 or (stagnant and opening >= 0.06):
            info["reason"] = "opening"
        elif step - self.last_hold <= 6:
            info["reason"] = "cooldown"
        elif alt is None or views[alt][1] < need + 0.035:
            info["reason"] = "insufficient_support"
        else:
            # Charge the opportunity cost of leaving only when there is a
            # real, nearby alternative. This is a bounded soft preference.
            scores[alt] += min(0.48, 2.4 * (views[alt][1] - need))
            if scores[alt] > scores[depart]:
                self.last_hold = step
                info.update(held=True, reason="inspect_before_exit")
            else:
                info["reason"] = "travel_more_useful"
        return info


def price_return(candidates, eligible, scores, start, history, mission, opportunity):
    """Estimate the route cost of a repair *before* choosing a persistent goal.

    A prefix can head into new space while the rest of the checked route
    crosses a known corridor. For a repair with no opening, reserve some
    travel for coming back out along that corridor. Never divert a flight.
    """
    from route_cost import samples

    if mission["mode"] == "travel" or len(eligible) < 2:
        return None
    before = max(eligible, key=scores.__getitem__)
    charges = {}
    for i in eligible:
        c = candidates[i]
        meta = c.get("region_meta") or {}
        if meta.get("region_kind") != "quality" or c["full_route_m"] < 0.60:
            continue
        opened = max(opportunity(c["goal"]), opportunity(c["path"][-1]))
        scale = float(np.clip(1.0 - opened / 0.16, 0.0, 1.0))
        if scale == 0:
            continue
        points, arc, length = samples(start, c["checked_route"])
        repeated = length * history.overlap(points, arc)
        # Long indirect approaches often put the camera on the far side
        # of a wall. Include the checked suffix even during a local turn.
        direct = float(np.linalg.norm(c["goal"][:3, 3] - start))
        detour = max(0.0, length - direct - 0.25)
        suffix = max(0.0, c["remaining_route_m"])
        reserve = min(1.1, 0.40 * repeated + 0.22 * detour + 0.13 * suffix)
        charges[i] = scale * reserve
        scores[i] -= charges[i]
    after = max(eligible, key=scores.__getitem__)
    return dict(
        before=int(before),
        after=int(after),
        before_cost=float(charges.get(before, 0.0)),
        after_cost=float(charges.get(after, 0.0)),
    )
