"""Filter eligible goals at the start of a refinement mission.

With no active region, prefer candidates with positive observed repair or
complement value. Existing path and score values are reused. Restricting
the candidate pool can change the selected goal and subsequent trajectory.
"""


def restrict(phase, mission, eligible, candidates):
    before = list(eligible)
    quality = []
    for i in before:
        c = candidates[i]
        m = c.get("region_meta")
        q = c.get("quality_info", {})
        if (
            m
            and m.get("region_kind") == "quality"
            and q.get("repair_value", 0.0) + q.get("complement_value", 0.0) > 1e-9
        ):
            quality.append(i)
    use = phase == "refine" and mission.get("region_id") is None and bool(quality)
    after = quality if use else before
    evidence = dict(
        schema="refine_quality_mission_v4",
        phase=phase,
        mission_region_id=mission.get("region_id"),
        mission_mode=mission.get("mode"),
        eligible_before=before,
        positive_quality_indices=quality,
        applied=use,
        eligible_after=after,
        reason="new_refine_mission_requires_observed_quality"
        if use
        else "preserve_active_mission"
        if mission.get("region_id") is not None
        else "no_positive_checked_quality_goal"
        if phase == "refine"
        else "explore_unchanged",
    )
    return after, evidence


def verify_record(d):
    """Reconstruct the decision from saved goal terms for offline verification."""
    import numpy as np

    x = d["refine_quality_selection"]
    assert x["schema"] == "refine_quality_mission_v4"
    assert x["phase"] == d["refine_v2_phase"]
    before = x["eligible_before"]
    assert (
        before and len(set(before)) == len(before) and all(0 <= i < d["candidate_count"] for i in before)
    )
    quality = []
    for i in before:
        j = d["components"][i]["goal_evaluation_index"]
        if j is None:
            continue
        g = d["goal_evaluations"][j]
        if g.get("region_kind") != "quality":
            continue
        # goal_record stores already-safe, novelty-weighted [repair, complement].
        t = np.asarray(g["quality_terms"], dtype=float)
        pair = np.minimum(1.0, t.sum(axis=0) * 0.2**2 / 2.0)
        if float(pair.sum()) > 1e-9:
            quality.append(i)
    applied = d["refine_v2_phase"] == "refine" and x["mission_region_id"] is None and bool(quality)
    expected = quality if applied else before
    assert quality == x["positive_quality_indices"] and applied == x["applied"]
    assert expected == x["eligible_after"] == d["eligible_indices"]
    assert set(expected) <= set(before) and d["selected"] == max(expected, key=lambda i: d["scores"][i])
    if applied:
        assert (d["selected_region_id"] or 0) < 0
    return applied
