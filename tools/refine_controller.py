"""Online-only phase controller; constants do not depend on final run budget.

No held-out images, simulator probes, learned parameters, or path relaxation.
Opportunity absence is a deterministic sampled observed-map proxy, not proof
of whole-scene completion. Cooling a region alone never establishes absence.
"""

import numpy as np
from scipy.spatial import cKDTree

CONFIG = dict(
    min_observations=20,
    window=20,
    stable_low=5,
    reopen_streak=3,
    free_gain_floor=4,
    unknown_gain_floor=4,
    gain_fraction=0.002,
    low_opportunity=0.02,
    reopen_opportunity=0.05,
    arrival_m=0.35,
    arrival_deg=30,
    travel_progress_m=0.05,
    viewpoint_trials=12,
    anchors=6,
    region_sample=64,
    refine_min_dwell=20,
    reopen_growth_factor=2.0,
    reopen_growth_floor=12,
)


def survey(regions, safe, position, visible, pose_matrix, pitches, path_check, size):
    """All current regions, deterministic safe view trials; no cooldown exclusion.

    Reuses original 0.45–2.5m observation geometry and observed-free LOS.
    Full route and every supercover segment are verified by path_check.
    """
    tree = cKDTree(safe) if len(safe) else None
    records = []
    best = 0.0
    for r in sorted(regions, key=lambda x: x["id"]):
        pts = r["points"]
        sample = pts[np.linspace(0, len(pts) - 1, min(len(pts), CONFIG["region_sample"]), dtype=int)]
        options = []
        seen = set()
        if tree is not None:
            for anchor in pts[np.linspace(0, len(pts) - 1, min(len(pts), CONFIG["anchors"]), dtype=int)]:
                ds, ids = tree.query(anchor, k=min(64, len(safe)), distance_upper_bound=2.5)
                valid = [
                    int(i)
                    for d, i in zip(np.atleast_1d(ds), np.atleast_1d(ids))
                    if np.isfinite(d) and d >= 0.45
                ]
                for j in np.linspace(0, len(valid) - 1, min(3, len(valid)), dtype=int) if valid else []:
                    xyz = safe[valid[j]]
                    delta = anchor - xyz
                    yaw = float(np.degrees(np.arctan2(delta[1], delta[0])))
                    desired = float(np.degrees(np.arctan2(delta[2], np.linalg.norm(delta[:2]))))
                    for pitch in sorted(pitches, key=lambda p: abs(p - desired))[:2]:
                        key = tuple(np.round(np.r_[xyz, yaw, pitch], 5))
                        if key not in seen:
                            seen.add(key)
                            options.append(pose_matrix(xyz, yaw, pitch))
        trials = []
        region_best = 0.0
        failures = int(r["memory"].get("no_gain_streak", 0))
        for m in options[: CONFIG["viewpoint_trials"]]:
            vis, _ = visible(m, sample)
            count = int(vis.sum())
            route = path_check(m) if count else None
            base = min(1.0, count * float(np.mean(size)) ** 2 / 2.0)
            value = base / (1 + failures) ** 2 if route is not None else 0.0
            region_best = max(region_best, value)
            trials.append(
                dict(
                    pose=m.tolist(),
                    visible_count=count,
                    sample_count=len(sample),
                    safe_route_length_m=route,
                    raw_value=base,
                    value=value,
                )
            )
        best = max(best, region_best)
        records.append(
            dict(
                region_id=int(r["id"]),
                frontier_count=len(pts),
                no_gain_streak=failures,
                cooldown_ignored_for_survey=True,
                best_value=region_best,
                trials=trials,
            )
        )
    return dict(
        best_value=best,
        regions=records,
        regions_total=len(regions),
        all_current_regions_considered=True,
        whole_scene_complete_claim=False,
        scope="deterministic sampled viewpoints in current observed safe component",
    )


def advance(state, step, free_count, unknown_count, opportunity, travel, qualification=False):
    if not state:
        state.update(
            phase="explore", history=[], low_streak=0, reopen_streak=0, last_step=-1, switches=[]
        )
    assert step > state["last_step"]
    state["last_step"] = int(step)
    history = state["history"]
    history.append([int(step), int(free_count), int(unknown_count)])
    history[:] = history[-(CONFIG["window"] + 1) :]
    old = history[0]
    free_gain = max(0, int(free_count) - old[1])
    unknown_gain = max(0, old[2] - int(unknown_count))
    complete = len(history) == CONFIG["window"] + 1
    free_limit = max(CONFIG["free_gain_floor"], CONFIG["gain_fraction"] * old[1])
    unknown_limit = max(CONFIG["unknown_gain_floor"], CONFIG["gain_fraction"] * old[2])
    plateau = complete and free_gain <= free_limit and unknown_gain <= unknown_limit
    # In exploration only the plateau and ongoing progress affect the switch.
    # During refinement a survey can affect the decision only after real growth.
    growth = complete and (
        free_gain > max(CONFIG["reopen_growth_floor"], CONFIG["reopen_growth_factor"] * free_limit)
        or unknown_gain
        > max(CONFIG["reopen_growth_floor"], CONFIG["reopen_growth_factor"] * unknown_limit)
    )
    if callable(opportunity):
        ready = (
            state["phase"] == "refine"
            and growth
            and step - state.get("refine_entered_step", step) >= CONFIG["refine_min_dwell"]
        )
        opportunity = opportunity() if ready else None
    best = None if opportunity is None else opportunity["best_value"]
    low = (
        None
        if best is None
        else opportunity["all_current_regions_considered"] and best <= CONFIG["low_opportunity"]
    )
    reopen = best is not None and best >= CONFIG["reopen_opportunity"]
    progressing = bool(
        travel.get("valid_goal") and travel.get("progress_m", 0.0) >= CONFIG["travel_progress_m"]
    )
    before = state["phase"]
    reason = None
    if qualification:
        state["phase"] = "explore" if step < 3 else "refine"
        reason = "qualification_branch_override_only"
    elif before == "explore":
        satisfied = (
            step >= CONFIG["min_observations"]
            and plateau
            and (opportunity is None or opportunity["all_current_regions_considered"])
            and not progressing
        )
        state["low_streak"] = state["low_streak"] + 1 if satisfied else 0
        if state["low_streak"] >= CONFIG["stable_low"]:
            state.update(phase="refine", reopen_streak=0, refine_entered_step=int(step))
            reason = "sustained_observed_map_plateau"
    else:
        entered = state.setdefault(
            "refine_entered_step",
            next((x["step"] for x in reversed(state["switches"]) if x["after"] == "refine"), int(step)),
        )
        reopen = bool(reopen and growth and step - entered >= CONFIG["refine_min_dwell"])
        state["reopen_streak"] = state["reopen_streak"] + 1 if reopen else 0
        if state["reopen_streak"] >= CONFIG["reopen_streak"]:
            state.update(phase="explore", low_streak=0)
            reason = "sustained_actual_growth_and_frontier_opportunity_returned"
    changed = before != state["phase"]
    if changed:
        state["switches"].append(dict(step=int(step), before=before, after=state["phase"], reason=reason))
    ev = dict(
        schema="observed_refine_v3_actual_progress",
        step=int(step),
        observed_free_count=int(free_count),
        unknown_count=int(unknown_count),
        window_complete=complete,
        free_growth_last20=free_gain,
        unknown_reduction_last20=unknown_gain,
        free_gain_threshold=free_limit,
        unknown_gain_threshold=unknown_limit,
        plateau=bool(plateau),
        frontier_low=bool(low),
        best_actionable_opportunity=best,
        travel_progressing=progressing,
        low_streak=state["low_streak"],
        reopen_streak=state["reopen_streak"],
        phase_changed=changed,
        switch_reason=reason,
        qualification_override=qualification,
        whole_scene_complete_claim=False,
        config=CONFIG,
    )
    state["evidence"] = ev
    return state["phase"], ev
