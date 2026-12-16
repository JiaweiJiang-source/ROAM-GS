"""Reuse visibility and path computations within one observation."""

import functools
import numpy as np
from numba import njit
from fast_path import install as install_paths


@njit(cache=True)
def clear_rays(origin, rel, target, fractions, bb, size, start, free):
    """The same half-voxel ray samples, with early exit on the first occluder."""
    ok = np.ones(len(rel), dtype=np.bool_)
    nx, ny, nz = free.shape
    for i in range(len(rel)):
        for t in fractions:
            x = int(np.floor((origin[0] + rel[i, 0] * t - bb[0]) / size[0]))
            y = int(np.floor((origin[1] + rel[i, 1] * t - bb[1]) / size[1]))
            z = int(np.floor((origin[2] + rel[i, 2] * t - bb[2]) / size[2]))
            if not (0 <= x < nx and 0 <= y < ny and 0 <= z < nz):
                ok[i] = False
                break
            if free[x, y, z] or (x, y, z) == start:
                continue
            if x != target[i, 0] or y != target[i, 1] or z != target[i, 2]:
                ok[i] = False
                break
    return ok


def _key(a):
    a = np.asarray(a)
    return (a.dtype.str, a.shape, a.tobytes())


def install(planner):
    engine = install_paths(planner)
    geometry = planner.geometry
    segment = planner.safe_segment
    prepare_terms = planner.prepare_terms
    terms = planner.terms
    segments = {}
    views = {}
    stats = {}

    @functools.wraps(geometry)
    def geometry_once(vm):
        segments.clear()
        views.clear()
        stats.clear()
        stats.update(segment_calls=0, segment_hits=0, term_calls=0, term_hits=0)
        return geometry(vm)

    @functools.wraps(segment)
    def same_segment(a, b):
        stats["segment_calls"] += 1
        key = (_key(a), _key(b))
        if key in segments:
            stats["segment_hits"] += 1
            return segments[key]
        value = segment(a, b)
        segments[key] = value
        return value

    @functools.wraps(prepare_terms)
    def prepare_surface():
        # Invalidate even if the recomputed samples happen to be identical.
        views.clear()
        return prepare_terms()

    @functools.wraps(terms)
    def same_view(m):
        stats["term_calls"] += 1
        key = _key(m)
        if key in views:
            stats["term_hits"] += 1
        else:
            views[key] = tuple(x.copy() for x in terms(m))
        # Preserve independent-return semantics; callers cannot mutate the cache.
        return tuple(x.copy() for x in views[key])

    planner.geometry = geometry_once
    planner.safe_segment = same_segment
    planner.prepare_terms = prepare_surface
    planner.terms = same_view
    planner.exact_cache_stats = stats
    return engine
