"""Goal repair/complement opportunities from accepted RGBD only.

Values are bounded proxies, not predicted PSNR or calibrated information gain.
No simulator/held-out access. Geometry is checked by the planner's original
visibility and complete safe-path predicates. Negative IDs isolate quality
missions from frontier IDs. All persistent feedback is JSON serializable.
"""

import math
import numpy as np
from scipy.spatial import cKDTree

SCHEMA = "goal_unknown_repair_complement_v1"
CONFIG = dict(
    weight=0.5,
    route_discount_m=6.0,
    surface_area_scale_m2=2.0,
    patch_size_m=1.0,
    quality_threshold=0.2,
    quality_proposals=20,
    region_trials=12,
    region_limit=12,
    anchors=6,
    min_view_distance_m=0.45,
    max_view_distance_m=2.5,
    same_direction_deg=30.0,
    no_gain_visits=3,
    cooldown_steps=20,
    residual_improvement=0.01,
    missing_improvement=0.05,
    explore_weights=[1.0, 0.35, 0.20],
    refine_weights=[0.25, 1.0, 0.60],
)


def weights(phase):
    if phase not in ("explore", "refine"):
        raise ValueError(phase)
    return np.asarray(CONFIG[phase + "_weights"], dtype=float)


def initialize():
    return dict(next_id=-1, patches={}, pending=None, last_observation=0, last_outcome=None)


def patch_key(point):
    return ",".join(str(int(x)) for x in np.floor(np.asarray(point) / CONFIG["patch_size_m"]))


def regions(state, points, rows, step):
    """Create goals even when no frontier exists; stable spatial-patch IDs."""
    groups = {}
    for i, (p, r) in enumerate(zip(points, rows)):
        residual = min(1.0, float(r["residual"]) / 0.15)
        need = max(float(r["missing"]), residual, 0.35 if len(r["dirs"]) < 2 else 0.0)
        if need >= CONFIG["quality_threshold"]:
            groups.setdefault(patch_key(p), []).append(i)
    result = []
    for key, ids in sorted(groups.items()):
        if key not in state["patches"]:
            state["patches"][key] = dict(
                id=state["next_id"],
                attempts=0,
                no_gain_streak=0,
                cooldown_until=0,
                searches=0,
                last_seen=step,
                last_observed=-1,
                members=[],
                revealed_total=0,
            )
            state["next_id"] -= 1
        memory = state["patches"][key]
        memory["last_seen"] = int(step)
        pts = np.asarray(points)[ids]
        result.append(
            dict(
                id=memory["id"],
                points=pts,
                center=pts.mean(0),
                count=len(ids),
                memory=memory,
                cooled=step < memory["cooldown_until"],
                surface_indices=ids,
                kind="quality",
                patch_key=key,
            )
        )
    return result


def directions(pose, points):
    delta = np.asarray(pose)[:3, 3] - np.asarray(points)
    return delta / np.maximum(np.linalg.norm(delta, axis=1, keepdims=True), 1e-12)


def directional_residual(goal_terms, goal_dirs, prefix_terms, prefix_dirs):
    """Subtract only same-surface/same-channel/similar-direction opportunity.

    Different view directions retain value. max, not sum, prevents repeated
    samples along one prefix from inventing multiple units of the same reward.
    """
    g = np.asarray(goal_terms, float)
    covered = np.zeros_like(g)
    for t, d in zip(prefix_terms, prefix_dirs):
        same = (
            np.sum(np.asarray(d) * goal_dirs, axis=1)
            >= math.cos(math.radians(CONFIG["same_direction_deg"])) - 1e-12
        )
        covered = np.maximum(covered, np.asarray(t) * same[:, None])
    return np.maximum(g - covered, 0.0), covered


def goal_record(unknown_goal, terms, dirs, novelty, phase, cell_size, full_route, safe):
    # terms columns follow existing planner: first/complement/repair.
    a = np.asarray(terms, float)[:, [2, 1]] * float(novelty) if safe else np.zeros((len(terms), 2))
    pair = np.minimum(1.0, a.sum(0) * cell_size**2 / CONFIG["surface_area_scale_m2"])
    w = weights(phase)
    value = float(w @ np.r_[unknown_goal["value"], pair])
    return dict(
        terms=a,
        directions=np.asarray(dirs),
        novelty=float(novelty),
        repair_value=float(pair[0]),
        complement_value=float(pair[1]),
        value=value,
        rank_prior=value / (1 + max(0.0, full_route) / CONFIG["route_discount_m"]),
    )


def contribution(
    unknown_terms, quality_goal, prefix_terms, prefix_dirs, remaining, phase, cell_size, *, trace=True
):
    p = [np.asarray(t)[:, [2, 1]] * quality_goal["novelty"] for t in prefix_terms]
    residual, covered = directional_residual(
        quality_goal["terms"], quality_goal["directions"], p, prefix_dirs
    )
    pair = np.minimum(1.0, residual.sum(0) * cell_size**2 / CONFIG["surface_area_scale_m2"])
    values = np.r_[unknown_terms["residual_goal_value"], pair]
    w = weights(phase)
    discount = 1 / (1 + max(0.0, float(remaining)) / CONFIG["route_discount_m"])
    weighted = w * values
    bonus = CONFIG["weight"] * discount * float(weighted.sum())
    return dict(
        goal_value_schema=SCHEMA,
        goal_phase=phase,
        goal_channel_weights=w.tolist(),
        goal_channel_values=values.tolist(),
        goal_weighted_channels=weighted.tolist(),
        goal_channel_bonuses=(CONFIG["weight"] * discount * weighted).tolist(),
        quality_residual_terms=residual.tolist() if trace else None,
        quality_covered_terms=covered.tolist() if trace else None,
        goal_route_discount=discount,
        goal_weight=CONFIG["weight"],
        goal_bonus=bonus,
    )


def proposals(
    regions_,
    safe,
    position,
    step,
    visible,
    pose_matrix,
    pitches,
    view_value,
    locked_id=None,
    prefer_local=False,
    inspection=None,
):
    """Quality-specific viewpoints, independent of frontier quota/radius.

    view_value uses observed surface defects and direction diversity, never GT.
    The caller checks whole safe routes before any candidate becomes eligible.
    """
    if not len(safe):
        return [], []
    tree = cKDTree(safe)
    pools = []
    records = []
    order = sorted(
        regions_,
        key=lambda r: (
            r["id"] != locked_id,
            r["cooled"],
            r["memory"]["no_gain_streak"],
            r["memory"]["searches"],
            float(np.linalg.norm(r["center"] - position)),
            r["id"],
        ),
    )
    if prefer_local and locked_id is None:
        # Give up to half the trials to nearby unresolved defects. Preserve
        # global candidates so a region across the building remains eligible.
        rank = []
        for r in order:
            d = float(np.linalg.norm(r["center"] - position))
            mem = r["memory"]
            if d <= 4.0 and not r["cooled"]:
                penalty = d + 0.25 * mem["searches"] + 2 * mem["no_gain_streak"]
                if inspection is not None:
                    penalty = (
                        abs(d - 1.5)
                        + 0.18 * mem["searches"]
                        + 2 * mem["no_gain_streak"]
                        - 0.15 * min(r["count"], 6)
                    )
                rank.append((penalty, r["id"], r))
        local = [x[-1] for x in sorted(rank)[: CONFIG["region_limit"] // 2]]
        local_ids = {r["id"] for r in local}
        order = local + [r for r in order if r["id"] not in local_ids]
    tested = 0
    for r in order:
        record = dict(
            id=r["id"],
            kind="quality",
            center=r["center"].tolist(),
            size=r["count"],
            status="pending",
            view_trials=[],
            path_rejections=0,
            valid_paths=0,
        )
        records.append(record)
        if r["cooled"]:
            record["status"] = "temporary_quality_cooldown"
            continue
        if tested >= CONFIG["region_limit"]:
            record["status"] = "deferred_quality_budget"
            continue
        tested += 1
        r["memory"]["searches"] += 1
        options = []
        used = set()
        pts = r["points"]
        sample = pts[np.linspace(0, len(pts) - 1, min(64, len(pts)), dtype=int)]
        for anchor in pts[np.linspace(0, len(pts) - 1, min(CONFIG["anchors"], len(pts)), dtype=int)]:
            ds, idx = tree.query(
                anchor, k=min(64, len(safe)), distance_upper_bound=CONFIG["max_view_distance_m"]
            )
            valid = [
                int(i)
                for d, i in zip(np.atleast_1d(ds), np.atleast_1d(idx))
                if np.isfinite(d) and d >= CONFIG["min_view_distance_m"]
            ]
            if prefer_local:
                # Offer a view from the near side of this patch, leaving the
                # existing close-up samples in the pool. The point has to
                # pass the same visibility and whole-route checks as all others.
                delta = position - anchor
                norm = np.linalg.norm(delta)
                if norm > 1e-6:
                    aim = anchor + delta * (np.clip(norm, 0.9, 1.8) / norm)
                    _, near_id = tree.query(aim)
                    distance = np.linalg.norm(safe[near_id] - anchor)
                    if CONFIG["min_view_distance_m"] <= distance <= CONFIG["max_view_distance_m"]:
                        valid.insert(0, int(near_id))
            for j in np.linspace(0, len(valid) - 1, min(3, len(valid)), dtype=int) if valid else []:
                xyz = safe[valid[j]]
                delta = anchor - xyz
                yaw = np.degrees(np.arctan2(delta[1], delta[0]))
                desired = np.degrees(np.arctan2(delta[2], np.linalg.norm(delta[:2])))
                for pitch in sorted(pitches, key=lambda x: abs(x - desired))[:2]:
                    m = pose_matrix(xyz, yaw, pitch)
                    key = tuple(np.round(m.reshape(-1), 5))
                    if key not in used:
                        used.add(key)
                        options.append(m)
        if inspection is not None:
            alternatives = inspection.nearby(r, position, safe, tree, pose_matrix, pitches)
            options = alternatives + options
            valid_views = inspection.fresh(options)
            options = [m for m, keep in zip(options, valid_views) if keep]
        pool = []
        for m in options[: CONFIG["region_trials"]]:
            vis, _ = visible(m, sample)
            count = int(vis.sum())
            value = float(view_value(m, r["surface_indices"])) if count else 0.0
            record["view_trials"].append(dict(pose=m.tolist(), visible_surface_count=count, value=value))
            if value > 0:
                pool.append(
                    dict(
                        pose=m,
                        region_id=r["id"],
                        region_kind="quality",
                        region_points=sample,
                        visible_count=count,
                        quality_patch=r["patch_key"],
                        novelty=1 / (1 + r["memory"]["no_gain_streak"]) ** 2,
                        view_value=value,
                    )
                )
        if inspection is not None:
            # Prefer comparable support with shorter motion. Score distance to
            # the current camera only here. Planning uses the checked path.
            pool.sort(
                key=lambda p: -p["view_value"] / (1 + 1.25 * np.linalg.norm(p["pose"][:3, 3] - position))
            )
            unique = {tuple(q["pose"].round(5).ravel()): q for q in pool}
            pools.append(list(unique.values())[:3])
        else:
            pools.append(sorted(pool, key=lambda p: -p["view_value"])[:3])
        record["status"] = "quality_viewpoint_path_pending" if pool else "no_visible_quality_opportunity"
    out = []
    seen = set()
    for j in range(3):
        for pool in pools:
            if j >= len(pool) or len(out) >= CONFIG["quality_proposals"]:
                continue
            q = pool[j]
            key = tuple(np.round(q["pose"].reshape(-1), 5))
            if key not in seen:
                seen.add(key)
                out.append(q)
    return out, records


def observe_outcome(
    state, step, pose, observed_points, before_residual, after_residual, before_missing, after_missing
):
    """Only actual next accepted image, same pixels before/after its update.

    No quality observation failures during travel. Missing pre-update render or
    zero common target pixels is inconclusive, never a success or failure.
    """
    if step <= state["last_observation"]:
        raise ValueError("repeated quality feedback")
    state["last_observation"] = int(step)
    p = state.get("pending")
    state["pending"] = None
    if p is None:
        state["last_outcome"] = None
        return None
    event = dict(
        region_id=p["region_id"],
        decision_step=p["step"],
        observed_step=int(step),
        observation_attempt=False,
        travel_only=not p["arrived"],
        quality_gain=False,
        release_reason=None,
        pixel_count=0,
    )
    same = np.allclose(p["endpoint_pose"], pose, atol=1e-5, rtol=0)
    if not same:
        raise AssertionError("quality feedback endpoint differs from execution")
    if p["arrived"] and before_residual is not None:
        target = np.asarray([int(k) for k in p["patch_key"].split(",")])
        ids = (np.floor(observed_points / CONFIG["patch_size_m"]) == target).all(axis=1)
        event["pixel_count"] = int(ids.sum())
        if ids.any():
            gain = float(np.mean(np.asarray(before_residual)[ids] - np.asarray(after_residual)[ids]))
            fill = float(np.mean(np.asarray(before_missing)[ids] - np.asarray(after_missing)[ids]))
            good = gain >= CONFIG["residual_improvement"] or fill >= CONFIG["missing_improvement"]
            event.update(
                observation_attempt=True,
                residual_reduction=gain,
                missing_reduction=fill,
                quality_gain=bool(good),
            )
            mem = state["patches"][p["patch_key"]]
            mem["attempts"] += 1
            mem["last_observed"] = int(step)
            mem["no_gain_streak"] = 0 if good else mem["no_gain_streak"] + 1
            if good:
                event["release_reason"] = "actual_arrival_quality_improved"
            elif mem["no_gain_streak"] >= CONFIG["no_gain_visits"]:
                mem["cooldown_until"] = int(step) + CONFIG["cooldown_steps"]
                event["release_reason"] = "three_actual_arrivals_without_quality_improvement"
    state["last_outcome"] = event
    return event
