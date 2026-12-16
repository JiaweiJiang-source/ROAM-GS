"""Persistent observed-region mission; route progress and arrival feedback are separate."""

import math
import numpy as np

SCHEMA = "probunknown_region_lock_route_v1"
CONFIG = dict(
    travel_prefixes=[10, 20, 30],
    observe_prefixes=[3, 6, 10],
    arrival_m=0.35,
    arrival_angle_deg=30.0,
    stall_window=5,
    min_route_reduction_m=0.10,
    minimum_travel_budget=12,
    maximum_travel_budget=90,
    budget_route_speed_m=0.5,
    budget_multiplier=3.0,
    budget_slack=6,
)


def initialize():
    return dict(
        region_id=None,
        mode="search",
        started=None,
        budget=None,
        route_history=[],
        view_goal=None,
        events=[],
        release_reason=None,
    )


def release(s, step, reason):
    if s["region_id"] is not None:
        s["events"].append(dict(step=int(step), region_id=s["region_id"], reason=reason))
    s.update(
        region_id=None,
        mode="search",
        started=None,
        budget=None,
        route_history=[],
        view_goal=None,
        release_reason=reason,
    )


def remap(s, old_members, regions, step):
    if s["region_id"] is None:
        return
    if any(r["id"] == s["region_id"] for r in regions):
        return
    hits = [(len(set(r["memory"]["members"]) & set(old_members)), r["id"]) for r in regions]
    n, rid = max(hits, default=(0, None))
    if n:
        s["region_id"] = rid
    else:
        release(s, step, "target_region_no_longer_present")


def route_length(start, path):
    p = np.concatenate([np.asarray(start)[None, :3, 3], np.asarray(path)[:, :3, 3]])
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())


def suffix_length(path, n):
    p = np.asarray(path)[n - 1 :, :3, 3]
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())


def arrived(pose, goal):
    return bool(
        np.linalg.norm(pose[:3, 3] - goal[:3, 3]) < CONFIG["arrival_m"]
        and np.degrees(np.arccos(np.clip(np.dot(pose[:3, 2], goal[:3, 2]), -1, 1)))
        < CONFIG["arrival_angle_deg"]
    )


def start(s, step, rid, goal, remaining):
    if s["region_id"] != rid:
        s.update(
            region_id=int(rid),
            mode="travel",
            started=int(step),
            budget=min(
                CONFIG["maximum_travel_budget"],
                max(
                    CONFIG["minimum_travel_budget"],
                    int(
                        math.ceil(
                            remaining / CONFIG["budget_route_speed_m"] * CONFIG["budget_multiplier"]
                        )
                    )
                    + CONFIG["budget_slack"],
                ),
            ),
            route_history=[],
            view_goal=np.asarray(goal).tolist(),
            release_reason=None,
        )


def feedback(s, step, goal, remaining):
    """Use independently replanned remaining route at each actual observed position."""
    if s["region_id"] is None or s["mode"] != "travel":
        return None
    if s["view_goal"] is None or not np.allclose(goal, s["view_goal"], atol=1e-5, rtol=0):
        s["route_history"] = []
        s["view_goal"] = np.asarray(goal).tolist()
    h = s["route_history"]
    h.append([int(step), float(remaining)])
    h[:] = h[-(CONFIG["stall_window"] + 1) :]
    event = dict(
        remaining_route_m=float(remaining),
        window=len(h) - 1,
        actual_route_reduction_m=(h[0][1] - h[-1][1]) if len(h) > 1 else None,
    )
    if step - s["started"] >= s["budget"]:
        release(s, step, "distance_scaled_travel_budget_exhausted")
    elif len(h) == CONFIG["stall_window"] + 1 and h[0][1] - h[-1][1] < CONFIG["min_route_reduction_m"]:
        release(s, step, "remaining_route_not_decreasing_over_five_observations")
    return event


def keep_candidates(candidates, limit, locked_goal=None):
    """Reserve current exact-goal longest safe prefix before any global thinning."""
    if len(candidates) <= limit:
        return candidates
    chosen = []
    if locked_goal is not None:
        ids = [i for i, c in enumerate(candidates) if np.linalg.norm(c["goal"] - locked_goal) < 1e-5]
        if ids:
            chosen.append(
                min(
                    ids,
                    key=lambda i: (candidates[i]["remaining_route_m"], -candidates[i]["prefix_route_m"]),
                )
            )
    groups = {}
    for i, c in enumerate(candidates):
        m = c.get("region_meta")
        if m is not None:
            groups.setdefault(m["region_id"], []).append(i)
    for ids in groups.values():
        i = min(ids, key=lambda i: (candidates[i]["remaining_route_m"], -candidates[i]["prefix_route_m"]))
        if i not in chosen and len(chosen) < limit:
            chosen.append(i)
    rest = [i for i in range(len(candidates)) if i not in chosen]
    n = limit - len(chosen)
    if n:
        chosen.extend(rest[i] for i in np.linspace(0, len(rest) - 1, n, dtype=int))
    return [candidates[i] for i in sorted(chosen)]


def eligible(candidates, s, goal):
    ids = list(range(len(candidates)))
    if s["region_id"] is not None:
        regional = [
            i
            for i, c in enumerate(candidates)
            if c.get("region_meta") and c["region_meta"]["region_id"] == s["region_id"]
        ]
        if regional:
            ids = regional
        else:
            return ids, "no_checked_prefix_for_locked_region"
        if s["mode"] == "travel" and goal is not None:
            exact = [i for i in ids if np.linalg.norm(candidates[i]["goal"] - goal) < 1e-5]
            if exact:
                ids = exact
    if ids and s["mode"] in ["travel", "search"]:
        # Across alternative viewpoints retain scoring; within each target use the
        # longest safe forward prefix (smallest remaining route), not a short spin.
        keep = []
        for i in ids:
            c = candidates[i]
            same = [j for j in ids if np.linalg.norm(candidates[j]["goal"] - c["goal"]) < 1e-5]
            best = min(
                same, key=lambda j: (candidates[j]["remaining_route_m"], -candidates[j]["prefix_route_m"])
            )
            if best not in keep:
                keep.append(best)
        ids = keep
    return ids, None
