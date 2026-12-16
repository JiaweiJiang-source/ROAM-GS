"""Optionally limit the depth used for new Gaussian updates during refinement.

A missing cutoff leaves the depth unchanged. This helper filters a copy and
leaves the recorded observation and previously mapped geometry intact.
"""
import math


def filter_depth(depth, phase, cutoff_m=None):
    if phase not in ("explore", "refine"):
        raise ValueError(phase)
    if cutoff_m is not None and (not math.isfinite(cutoff_m) or cutoff_m <= 0):
        raise ValueError(cutoff_m)
    active = phase == "refine" and cutoff_m is not None
    result = depth.clone() if hasattr(depth, "clone") else depth.copy()
    removed = (result > 0) & (result > cutoff_m) if active else result != result
    # No active filter means byte-identical copy, including existing invalids.
    if active:
        result[removed] = -1.0
    record = dict(
        phase=phase,
        enabled=active,
        cutoff_m=cutoff_m,
        scope="new_Gaussian_update_only",
        removed_pixels=int(removed.sum()) if active else 0,
        raw_depth_unchanged=True,
        history_retroactively_filtered=False,
        clamp_to_cutoff=False,
    )
    return result, record
