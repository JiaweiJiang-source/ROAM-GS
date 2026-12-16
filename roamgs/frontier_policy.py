"""Predeclared explore/refine controller. Only accepted observations and online map.
No held-out views, GT coverage, or assumed scene-completion oracle.
"""

import numpy as np
from scipy import ndimage


def schedule(phase):
    assert phase in ["explore", "refine"]
    exploring = phase == "explore"
    return dict(
        phase=phase,
        path_weight=0.03 if exploring else 0.10,
        frontier_endpoint_weight=1.30 if exploring else 0.325,
        frontier_union_weight=0.40 if exploring else 0.10,
        complement_endpoint_weight=0.50 if exploring else 1.0,
        complement_union_weight=0.15 if exploring else 0.30,
        repair_endpoint_weight=0.65 if exploring else 1.30,
        repair_union_weight=0.20 if exploring else 0.40,
        local_radius_m=2.0 if exploring else 0.5,
        frontier_proposals=30 if exploring else 6,
        frontier_target_radius_m=8.0,
        maximum_candidates=100,
    )


def reachable_frontiers(mask, start, front, bbox, size):
    """Conservative six-connected observed safe cells; no unknown-space reachability."""
    seed = np.zeros_like(mask, dtype=bool)
    if all(0 <= start[k] < mask.shape[k] for k in range(3)):
        seed[start] = True
    connected = ndimage.binary_propagation(
        seed, structure=ndimage.generate_binary_structure(3, 1), mask=mask
    )
    if not len(front) or not connected.any():
        return np.empty((0, 3)), connected
    ix = np.floor((front - bbox) / size).astype(int)
    inside = ((ix >= 0) & (ix < np.asarray(mask.shape))).all(1)
    distance = ndimage.distance_transform_edt(~connected, sampling=size)
    out = np.zeros(len(front), bool)
    j = ix[inside]
    out[inside] = distance[j[:, 0], j[:, 1], j[:, 2]] <= 0.8
    return front[out], connected


def advance(state, step, free_count, reachable_count, qualification=False):
    """Distinct actual steps only; minimum100, window50, low20, reopening5."""
    if not state:
        state.update(
            phase="explore", peak=0, history=[], low_streak=0, reopen_streak=0, last_step=-1, switches=[]
        )
    if step == state["last_step"]:
        return schedule(state["phase"]), state.get("evidence", {})
    assert step > state["last_step"]
    state["last_step"] = int(step)
    hist = state["history"]
    hist.append([int(step), int(free_count)])
    hist[:] = hist[-51:]
    state["peak"] = max(state["peak"], int(reachable_count))
    old = hist[0][1]
    gain = max(0, int(free_count) - old)
    plateau = len(hist) == 51 and gain <= max(32, 0.01 * old)
    low = reachable_count <= max(8, 0.02 * state["peak"])
    reopened = reachable_count >= max(24, 0.05 * state["peak"])
    before = state["phase"]
    reason = None
    if qualification:
        state["phase"] = "explore" if step < 3 else "refine"
        reason = "qualification_branch_override_only"
    elif before == "explore":
        state["low_streak"] = state["low_streak"] + 1 if step >= 100 and plateau and low else 0
        if state["low_streak"] >= 20:
            state.update(phase="refine", reopen_streak=0)
            reason = "observed_reachable_frontier_scarce_and_free_growth_plateau"
    else:
        state["reopen_streak"] = state["reopen_streak"] + 1 if reopened else 0
        if state["reopen_streak"] >= 5:
            state.update(phase="explore", low_streak=0)
            reason = "observed_reachable_frontier_reopened"
    changed = before != state["phase"]
    if changed:
        state["switches"].append(dict(step=int(step), before=before, after=state["phase"], reason=reason))
    ev = dict(
        step=int(step),
        observed_free_count=int(free_count),
        reachable_frontier_count=int(reachable_count),
        historical_frontier_peak=state["peak"],
        free_growth_last50=gain,
        window_complete=len(hist) == 51,
        low_frontier_threshold=max(8, 0.02 * state["peak"]),
        reopen_threshold=max(24, 0.05 * state["peak"]),
        plateau=bool(plateau),
        frontier_low=bool(low),
        low_streak=state["low_streak"],
        reopen_streak=state["reopen_streak"],
        phase_changed=changed,
        switch_reason=reason,
        qualification_override=qualification,
        whole_scene_complete_claim=False,
    )
    state["evidence"] = ev
    return schedule(state["phase"]), ev


def score(end, union, progress, length, rotation, revisit, c):
    return float(
        end[0]
        + 0.30 * union[0]
        + c["complement_endpoint_weight"] * end[1]
        + c["complement_union_weight"] * union[1]
        + c["repair_endpoint_weight"] * end[2]
        + c["repair_union_weight"] * union[2]
        + c["frontier_endpoint_weight"] * end[3]
        + c["frontier_union_weight"] * union[3]
        + 0.50 * np.clip(progress, -1, 1)
        - c["path_weight"] * length
        - 0.06 * rotation / 90.0
        - 0.25 * revisit
    )


def frontier_targets(frontier, safe, position, c):
    """Propose spatially separated targets facing the observed frontier.

    The path planner checks reachability after candidate generation.
    """
    n = c["frontier_proposals"]
    if not n or not len(frontier) or not len(safe):
        return []
    d = np.linalg.norm(frontier - position, axis=1)
    front = frontier[(d >= 0.5) & (d <= c["frontier_target_radius_m"])]
    if not len(front):
        return []
    front = front[np.linspace(0, len(front) - 1, min(len(front), 2048), dtype=int)]
    # Farthest-point sampling prevents one large nearby frontier owning the pool.
    first = int(np.argmax(np.linalg.norm(front - position, axis=1)))
    chosen = []
    distance = np.full(len(front), np.inf)
    for _ in range(min(n, len(front))):
        k = first if not chosen else int(np.argmax(distance))
        chosen.append(k)
        distance = np.minimum(distance, np.linalg.norm(front - front[k], axis=1))
        distance[chosen] = -1
    local_safe = safe[np.linalg.norm(safe - position, axis=1) <= c["frontier_target_radius_m"]]
    if not len(local_safe):
        return []
    out = []
    seen = set()
    for k in chosen:
        target = front[k]
        ds = np.linalg.norm(local_safe - target, axis=1)
        j = int(np.argmin(ds))
        if ds[j] > 0.8:
            continue
        xyz = local_safe[j]
        key = tuple(np.round(xyz, 5))
        if key in seen:
            continue
        delta = target - xyz
        if np.linalg.norm(delta) < 1e-6:
            delta = target - position
        yaw = float(np.degrees(np.arctan2(delta[1], delta[0])))
        pitch = float(np.degrees(np.arctan2(delta[2], max(1e-8, np.linalg.norm(delta[:2])))))
        seen.add(key)
        out.append((xyz, yaw, pitch))
    return out
