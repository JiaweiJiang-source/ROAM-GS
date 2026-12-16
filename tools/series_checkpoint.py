"""Save the trained map after the requested capture and its optimizer updates."""

import hashlib, json, os, pickle, random, shutil, time
from pathlib import Path
import numpy as np


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def write(p, x):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("x") as f:
        json.dump(x, f, indent=2, allow_nan=False)


def rng():
    import torch

    return hashlib.sha256(
        pickle.dumps(
            [
                random.getstate(),
                np.random.get_state(),
                torch.get_rng_state().numpy().tobytes(),
                *[x.cpu().numpy().tobytes() for x in torch.cuda.get_rng_state_all()],
            ]
        )
    ).hexdigest()


def requested(B):
    return B in json.loads(os.environ["SERIES_CHECKPOINTS"])


def capture(root, B, voxel, method, rows):
    if not requested(B):
        return
    from threshold_hooks import _latest, finalize_snapshot

    root = Path(root).resolve()
    cp = root / "checkpoints" / f"O{B:04d}"
    cp.mkdir(parents=True, exist_ok=False)
    before = rng()
    t0 = time.time()
    latest = _latest[str(root)]
    assert latest["B"] == B
    _latest[str(cp)] = latest
    try:
        model = finalize_snapshot(cp)
    finally:
        del _latest[str(cp)]
    from optimizer_witness import verify_admissions

    shutil.copy2(root / "OPTIMIZER_ADMISSIONS.jsonl", cp / "OPTIMIZER_ADMISSIONS.jsonl")
    steps = verify_admissions(cp / "OPTIMIZER_ADMISSIONS.jsonl", B)
    if len(rows) != B or rows[-1]["optimizer_steps"] != steps or steps != 10 * B:
        raise RuntimeError("Checkpoint does not match the optimizer history")
    rows = json.loads(json.dumps(rows))
    shutil.copy2(root / "TIMELINE.json", cp / "TIMELINE.json")
    for n in ["CONFIG.json", "RUN_IDENTITY.json", "UAV_IDENTITY.json"]:
        if (root / n).exists():
            shutil.copy2(root / n, cp / n)
    (cp / "observations").mkdir()
    shutil.copy2(root / "observations/observations.jsonl", cp / "observations/observations.jsonl")
    (cp / "frames").mkdir()
    for k in ["rgb", "gs"]:
        shutil.copy2(root / "frames" / f"{B - 1:04d}_{k}.png", cp / "frames" / f"{B - 1:04d}_{k}.png")
    rows[-1]["saved_gs"] = str(cp / "frames" / f"{B - 1:04d}_gs.png")
    write(cp / "LEDGER_ROWS.json", rows)
    # Full internal occupancy evidence, including unknown cells; world frame metres.
    arrays = {
        k: getattr(voxel, k).detach().cpu().numpy().copy()
        for k in [
            "voxel_centers",
            "voxel_lo",
            "unexplored_mask",
            "planning_mask",
            "roi_mask",
            "dim",
            "size",
            "bbox",
        ]
    }
    arrays["occupied"] = voxel.occ_mask.detach().cpu().numpy().copy()
    arrays["free"] = voxel.free_mask.detach().cpu().numpy().copy()
    arrays["unknown"] = voxel.unknown_mask.detach().cpu().numpy().copy()
    arrays["frontier"] = voxel.frontier_mask.detach().cpu().numpy().copy()
    assert np.isfinite(arrays["voxel_centers"]).all() and np.isfinite(arrays["voxel_lo"]).all()
    np.savez_compressed(cp / "VOXEL_MAP.npz", **arrays)
    write(
        cp / "VOXEL_MAP.json",
        dict(
            frontier_definition="free_adjacent_probability_unknown_6_v1",
            frontier_adjacency=6,
            unknown_definition="free_thres < p_occupied < occ_thres",
            unexplored_definition="never_observed_history_only",
            frontier=int(arrays["frontier"].sum()),
            kind="actual_internal_ActiveGS_occupancy_voxel_map",
            not_ground_truth=True,
            not_mesh_voxelization=True,
            coordinate_frame="active_z_up_aligned_stage_v2",
            units="metres",
            size_m=arrays["size"].tolist(),
            bbox=arrays["bbox"].tolist(),
            count=len(arrays["voxel_lo"]),
            occupied=int(arrays["occupied"].sum()),
            free=int(arrays["free"].sum()),
            unknown=int(arrays["unknown"].sum()),
            unexplored=int(arrays["unexplored_mask"].sum()),
            occ_threshold=float(voxel.occ_thres),
            free_threshold=float(voxel.free_thres),
            source_class=type(voxel).__module__ + "." + type(voxel).__name__,
            phase="after RGBD/GS update, before next planning call",
            planning_mask_note="last planner mask; not recomputed for visualization",
        ),
    )
    after = rng()
    assert before == after, "Snapshot changed RNG"
    files = {str(p.relative_to(cp)): sha(p) for p in cp.rglob("*") if p.is_file()}
    write(
        cp / "CHECKPOINT.json",
        dict(
            schema="continuous_exact_post_update_v1",
            source_run=str(root),
            method=method,
            actual_O=B,
            actual_B=B,
            actual_U=rows[-1]["optimizer_steps"],
            maximum_O=int(os.environ["OBSERVATION_BUDGET"]),
            model_sha256=model["sha256"],
            rng_before=before,
            rng_after=after,
            rng_unchanged=True,
            heldout_used_online=False,
            files=files,
            created=time.time(),
            snapshot_seconds=time.time() - t0,
            training_restarted=False,
        ),
    )
    if (root / "RESUME_PROVENANCE.json").exists():
        q = json.loads((cp / "CHECKPOINT.json").read_text())
        q.update(
            continuation_branch=True,
            resume_parent=json.loads((root / "RESUME_PROVENANCE.json").read_text()),
            bitwise_equivalent_uninterrupted=False,
        )
        (cp / "CHECKPOINT.json").write_text(json.dumps(q, indent=2))
    (cp / "READY").write_text(sha(cp / "CHECKPOINT.json") + "\n")
    print("EXACT_CHECKPOINT_READY", str(cp), flush=True)
