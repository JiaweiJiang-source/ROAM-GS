"""Estimate potential information gain from boundary entropy in the observed map."""

import numpy as np

SCHEMA = "goal_value_entropy_residual_v1"
CONFIG = dict(
    weight=0.5, route_discount_m=6.0, entropy_scale_bits=32.0, unknown_sample_cap=256, novelty_floor=0.2
)


def sample_unknown(frontier, unknown):
    adjacent = np.zeros_like(unknown, dtype=bool)
    for axis in range(3):
        a = [slice(None)] * 3
        b = a.copy()
        a[axis] = slice(None, -1)
        b[axis] = slice(1, None)
        adjacent[tuple(a)] |= frontier[tuple(b)]
        adjacent[tuple(b)] |= frontier[tuple(a)]
    ids = np.flatnonzero(adjacent.reshape(-1) & unknown.reshape(-1))
    n = len(ids)
    if n > CONFIG["unknown_sample_cap"]:
        ids = ids[np.linspace(0, n - 1, CONFIG["unknown_sample_cap"], dtype=int)]
    return ids, n


def entropy(probability):
    p = np.asarray(probability, dtype=np.float64)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def goal_record(mask, novelty, safe, full_route, H):
    valid = np.asarray(mask, bool) if safe else np.zeros_like(mask, dtype=bool)
    bits = float(H[valid].sum())
    value = float(-np.expm1(-bits / CONFIG["entropy_scale_bits"]) * novelty)
    return dict(
        mask=valid,
        novelty=float(novelty),
        safe=bool(safe),
        entropy_bits=bits,
        value=value,
        rank_prior=value / (1 + float(full_route) / CONFIG["route_discount_m"]),
    )


def contribution(goal, prefix_mask, remaining, H):
    ids = np.flatnonzero(goal["mask"] & ~np.asarray(prefix_mask, bool))
    bits = float(H[ids].sum())
    residual = float(-np.expm1(-bits / CONFIG["entropy_scale_bits"]) * goal["novelty"])
    discount = 1 / (1 + max(0.0, float(remaining)) / CONFIG["route_discount_m"])
    return dict(
        goal_visible_indices=np.flatnonzero(goal["mask"]).tolist(),
        prefix_visible_indices=np.flatnonzero(prefix_mask).tolist(),
        residual_unknown_indices=ids.tolist(),
        goal_entropy_bits=goal["entropy_bits"],
        residual_entropy_bits=bits,
        goal_novelty=goal["novelty"],
        goal_full_path_safe=goal["safe"],
        goal_value=goal["value"],
        residual_goal_value=residual,
        goal_route_discount=discount,
        goal_weight=CONFIG["weight"],
        goal_bonus=CONFIG["weight"] * discount * residual,
    )
