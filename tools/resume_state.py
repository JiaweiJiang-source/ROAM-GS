"""Save the current mapper and planner state after a completed frame."""

from pathlib import Path
import json, hashlib, os, random, time
import numpy as np
import torch


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def put(p, x):
    p = Path(p)
    q = p.with_suffix(".tmp")
    q.write_text(json.dumps(x, indent=2))
    q.replace(p)


def durable_runtime(mapper, planner, rec, out, B, updates):
    # Persist complete future-barrier state so a later interruption need not reconstruct history.
    if B % 25 and B != 1000:
        return
    from threshold_hooks import gaussian_payload
    from series_checkpoint import sha

    def cpu(x):
        if torch.is_tensor(x):
            return x.detach().cpu().clone()
        if isinstance(x, dict):
            return {k: cpu(v) for k, v in x.items()}
        if isinstance(x, list):
            return [cpu(v) for v in x]
        return x

    gm = mapper.gaussian_map
    vm = mapper.voxel_map
    fields = [
        "pose",
        "init",
        "step",
        "surface",
        "history",
        "goal",
        "goal_age",
        "phase_state",
        "policy",
        "region_state",
        "region_pending",
        "region_goal",
        "mission",
        "quality_state",
        "quality_outcome",
    ]
    state = dict(
        B=B,
        U=updates,
        model=cpu(gaussian_payload(gm)),
        training_performance=cpu(gm.training_performance),
        voxel={
            k: cpu(getattr(vm, k)) for k in ["voxel_lo", "unexplored_mask", "planning_mask", "roi_mask"]
        },
        planner={k: cpu(getattr(planner, k)) for k in fields if hasattr(planner, k)},
        rng=dict(
            python=random.getstate(),
            numpy=np.random.get_state(),
            torch=torch.get_rng_state(),
            cuda=torch.cuda.get_rng_state_all(),
        ),
        recorder=dict(
            time_dict=rec.time_dict,
            accum_path_length=rec.accum_path_length,
            global_path_dict=cpu(rec.global_path_dict),
            pose_id=rec.pose_id,
        ),
        RGBD_ledger=str(out / "TIMELINE.json"),
        source_binding=os.environ.get("RESUME_SOURCE_MANIFEST"),
        at=time.time(),
    )
    d = out / "resume_runtime"
    d.mkdir(exist_ok=True)
    f = d / f"O{B:04d}.pt"
    tmp = f.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(f)
    put(
        d / "LATEST.json",
        dict(B=B, U=updates, file=str(f), sha256=sha(f), fully_restorable_after_update=True),
    )
