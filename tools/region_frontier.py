"""Observed-map frontier regions, validated viewpoints, and actual-gain memory.
No simulator/renderer calls, ground truth or held-out references. Deterministic.
"""

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

CONFIG = dict(
    cluster_connectivity=26,
    local_target_radius_m=8.0,
    viewpoint_min_distance_m=0.45,
    viewpoint_max_distance_m=2.5,
    viewpoint_trials_per_region=12,
    max_regions_evaluated=12,
    max_frontier_proposals=30,
    observation_failure_visits=3,
    no_gain_cells=2,
    cooldown_observations=20,
    local_zero_gain_window=10,
    novelty_floor=0.2,
)


def initialize():
    return dict(
        next_id=0, regions={}, pending=None, recent_gains=[], recent_frontier_utilities=[], last_step=-1
    )


def observe_outcome(state, step, free_count, unknown):
    """One outcome per accepted RGBD, measured against the previous online map."""
    if state["last_step"] == step:
        return None
    state["last_step"] = int(step)
    p = state.get("pending")
    if not p:
        return None
    new_free = max(0, int(free_count) - p["free_before"])
    ids = np.asarray(p["unknown_ids"], dtype=np.int64)
    revealed = int((~unknown.reshape(-1)[ids]).sum()) if len(ids) else 0
    attempted = p["endpoint_visible"] > 0
    event = dict(
        region_id=p["region_id"],
        decision_step=p["step"],
        observed_step=int(step),
        new_free_cells=new_free,
        target_unknown_revealed=revealed,
        observation_attempt=attempted,
        travel_only=not attempted,
    )
    r = state["regions"].get(str(p["region_id"]))
    if r is not None:
        r["last_observed"] = int(step)
        if attempted:
            r["attempts"] += 1
            r["revealed_total"] += revealed
            good = revealed > CONFIG["no_gain_cells"] or new_free > CONFIG["no_gain_cells"]
            r["no_gain_streak"] = 0 if good else r["no_gain_streak"] + 1
            if r["no_gain_streak"] >= CONFIG["observation_failure_visits"]:
                r["cooldown_until"] = int(step) + CONFIG["cooldown_observations"]
                event["release_reason"] = "three_actual_view_visits_without_gain"
        # Travel success/failure is assessed by remaining route, never by map gain.
    state["recent_gains"] = (state["recent_gains"] + [new_free])[-50:]
    state["pending"] = None
    return event


def clusters(state, front, bbox, size, dim, step):
    """Track regions by exact observed voxel overlap; preserve no-gain history."""
    mask = np.zeros(tuple(dim), dtype=bool)
    ix = np.floor((front - bbox) / size).astype(int)
    inside = ((ix >= 0) & (ix < np.asarray(dim))).all(1)
    ix = ix[inside]
    if len(ix):
        mask[tuple(ix.T)] = True
    labels, n = ndimage.label(mask, structure=np.ones((3, 3, 3), dtype=bool))
    objects = ndimage.find_objects(labels)
    old = state["regions"]
    claimed = set()
    out = []
    oldsets = {k: set(r["members"]) for k, r in old.items() if step - r["last_seen"] <= 50}
    pieces = []
    for label, sl in enumerate(objects, 1):
        if sl is None:
            continue
        local = np.argwhere(labels[sl] == label)
        xyz = local + np.array([a.start for a in sl])
        bins = np.floor((bbox + (xyz + 0.5) * size) / 2.0).astype(int)
        for key in np.unique(bins, axis=0):
            pieces.append(xyz[(bins == key).all(1)])
    for xyz in pieces:
        ids = np.ravel_multi_index(xyz.T, tuple(dim)).tolist()
        members = set(ids)
        overlaps = [(len(members & s), k) for k, s in oldsets.items() if k not in claimed]
        hits, k = max(overlaps, default=(0, None))
        if hits == 0:
            k = str(state["next_id"])
            state["next_id"] += 1
            old[k] = dict(
                id=int(k),
                attempts=0,
                no_gain_streak=0,
                revealed_total=0,
                cooldown_until=0,
                last_observed=-1,
                travel_stall=0,
                searches=0,
            )
        claimed.add(k)
        r = old[k]
        r.update(members=ids, last_seen=int(step))
        points = bbox + (xyz + 0.5) * size
        out.append(
            dict(
                id=int(k),
                points=points,
                center=points.mean(0),
                count=len(ids),
                memory=r,
                cooled=step < r["cooldown_until"],
            )
        )
    return out


def relocating(state, phase_evidence):
    recent = state["recent_frontier_utilities"][-CONFIG["local_zero_gain_window"] :]
    return bool(
        phase_evidence.get("plateau")
        and len(recent) == CONFIG["local_zero_gain_window"]
        and float(np.mean(recent)) <= 0.02
    )


def proposals(
    state,
    regions,
    safe,
    position,
    policy,
    step,
    visible,
    pose_matrix,
    pitches,
    is_relocating,
    view_opportunity=None,
):
    """Multiple deterministic safe locations per region; FOV+known-free LOS required.
    Full graph paths are checked by the caller. No reachability claim here.
    """
    records = []
    out = []
    seen = set()
    for r in regions:
        distance = float(np.min(np.linalg.norm(r["points"] - position, axis=1)))
        r["distance"] = distance
        r["record"] = dict(
            id=r["id"],
            size=r["count"],
            center=r["center"].tolist(),
            frontier_sample=r["points"][
                np.linspace(0, r["count"] - 1, min(24, r["count"]), dtype=int)
            ].tolist(),
            distance_m=distance,
            attempts=r["memory"]["attempts"],
            no_gain_streak=r["memory"]["no_gain_streak"],
            cooldown_until=r["memory"]["cooldown_until"],
            status="pending",
            view_trials=[],
            path_rejections=0,
            valid_paths=0,
        )
        records.append(r["record"])
    order = sorted(
        regions,
        key=lambda r: (
            r["id"] != state.get("locked_region_id"),
            r["cooled"],
            r["memory"]["attempts"] > 0,
            r["memory"].get("searches", 0),
            r["memory"]["attempts"],
            r["distance"],
            -r["count"],
            r["id"],
        ),
    )
    if not len(safe):
        for r in order:
            r["record"]["status"] = "no_connected_safe_camera_cells"
        return out, records
    tree = cKDTree(safe)
    tested = 0
    quota = min(CONFIG["max_frontier_proposals"], policy["frontier_proposals"])
    # Collect up to three distinct viewpoints per region, then round-robin across regions.
    pools = []
    for r in order:
        rec = r["record"]
        if r["cooled"]:
            rec["status"] = "temporary_no_gain_cooldown"
            continue
        if not is_relocating and r["distance"] > CONFIG["local_target_radius_m"]:
            rec["status"] = "outside_local_search_radius"
            continue
        if tested >= CONFIG["max_regions_evaluated"]:
            rec["status"] = "deferred_region_budget"
            continue
        tested += 1
        r["memory"]["searches"] = r["memory"].get("searches", 0) + 1
        pool = []
        points = r["points"]
        sample = points[np.linspace(0, len(points) - 1, min(64, len(points)), dtype=int)]
        anchors = points[np.linspace(0, len(points) - 1, min(6, len(points)), dtype=int)]
        options = []
        for anchor in anchors:
            dist, idx = tree.query(
                anchor, k=min(64, len(safe)), distance_upper_bound=CONFIG["viewpoint_max_distance_m"]
            )
            valid = [
                (float(d), int(i))
                for d, i in zip(np.atleast_1d(dist), np.atleast_1d(idx))
                if np.isfinite(d) and d >= CONFIG["viewpoint_min_distance_m"]
            ]
            # Near, middle and far safe viewpoints, instead of only the nearest voxel.
            if valid:
                for j in np.linspace(0, len(valid) - 1, min(3, len(valid)), dtype=int):
                    options.append((valid[j][1], anchor))
        used = set()
        for i, anchor in options:
            if len(rec["view_trials"]) >= CONFIG["viewpoint_trials_per_region"]:
                break
            xyz = safe[i]
            delta = anchor - xyz
            yaw = np.degrees(np.arctan2(delta[1], delta[0]))
            desired = np.degrees(np.arctan2(delta[2], np.linalg.norm(delta[:2])))
            # Keep the original three capture pitches; evaluate the best-aligned pitch first.
            for pitch in sorted(pitches, key=lambda p: abs(p - desired))[:2]:
                key = tuple(np.round(np.r_[xyz, yaw, pitch], 5))
                if key in used or len(rec["view_trials"]) >= CONFIG["viewpoint_trials_per_region"]:
                    continue
                used.add(key)
                m = pose_matrix(xyz, yaw, pitch)
                vis, _ = visible(m, sample)
                count = int(vis.sum())
                rec["view_trials"].append(
                    dict(
                        position=xyz.tolist(),
                        yaw=float(yaw),
                        pitch=float(pitch),
                        visible_frontier_sample=count,
                        sample_count=len(sample),
                        reason="visible" if count else "no_fov_or_known_free_line_of_sight",
                    )
                )
                if count and key not in seen:
                    pool.append(
                        dict(
                            pose=m,
                            region_id=r["id"],
                            visible_count=count,
                            region_points=sample,
                            novelty=max(CONFIG["novelty_floor"], 1 / (1 + r["memory"]["no_gain_streak"])),
                        )
                    )
        if view_opportunity is None:
            pool.sort(key=lambda q: -q["visible_count"])
        else:
            pool.sort(key=lambda q: -(view_opportunity(q["pose"]) + min(q["visible_count"], 16) / 64.0))
        pools.append(pool[:3])
        rec["status"] = "viewpoint_valid_path_pending" if pool else "no_valid_observation_viewpoint"
    for j in range(3):
        for pool in pools:
            if j >= len(pool) or len(out) >= quota:
                continue
            p = pool[j]
            key = tuple(np.round(p["pose"].reshape(-1), 5))
            if key in seen:
                continue
            seen.add(key)
            out.append(p)
    return out, records


def progress_gate(metadata, step, state):
    if not metadata or metadata.get("region_id") is None:
        return 0.0
    r = state["regions"].get(str(metadata["region_id"]))
    if r is None or step < r["cooldown_until"] or metadata.get("visible_count", 0) <= 0:
        return 0.0
    return float(
        min(1, metadata["visible_count"] / 8)
        * max(CONFIG["novelty_floor"], 1 / (1 + r["no_gain_streak"]))
    )


def make_pending(region, state, step, free_count, unknown, dim, endpoint_visible, travel_progress):
    band = np.zeros(tuple(dim), bool)
    band.reshape(-1)[region["memory"]["members"]] = True
    band = ndimage.binary_dilation(band, structure=np.ones((3, 3, 3), bool))
    return dict(
        region_id=region["id"],
        step=int(step),
        free_before=int(free_count),
        unknown_ids=np.flatnonzero(band.reshape(-1) & unknown.reshape(-1)).tolist(),
        endpoint_visible=int(endpoint_visible),
        travel_progress=float(travel_progress),
    )
