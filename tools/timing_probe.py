"""Passive inclusive CPU wall timings; no RNG, map, scoring or optimizer changes."""

import time
import json
import functools
from pathlib import Path


def install(planner, out):
    import refine_controller
    import surface_goal

    active = None

    def wrap(obj, name, label):
        original = getattr(obj, name)

        @functools.wraps(original)
        def measured(*args, **kwargs):
            start = time.perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                if active is not None:
                    row = active.setdefault(label, {"calls": 0, "seconds": 0.0})
                    row["calls"] += 1
                    row["seconds"] += time.perf_counter() - start

        setattr(obj, name, measured)

    for obj, name, label in [
        (planner, "geometry", "geometry"),
        (planner, "visible", "visibility"),
        (planner, "terms", "surface_terms"),
        (planner, "feasible", "full_path_safety"),
        (planner.path_planner, "search_goal", "path_search"),
        (refine_controller, "survey", "all_region_opportunity_survey"),
        (surface_goal, "proposals", "quality_proposals"),
    ]:
        wrap(obj, name, label)
    original_plan = planner.plan

    @functools.wraps(original_plan)
    def measured_plan(*args, **kwargs):
        nonlocal active
        active = {}
        start = time.perf_counter()
        try:
            return original_plan(*args, **kwargs)
        finally:
            row = dict(
                step=planner.step,
                total_seconds=time.perf_counter() - start,
                inclusive_timings=active,
                nested_timings_not_additive=True,
                no_random_calls=True,
                no_policy_changes=True,
            )
            active = None
            with (Path(out) / "PLANNER_TIMINGS.jsonl").open("a") as f:
                f.write(json.dumps(row) + "\n")

    planner.plan = measured_plan
