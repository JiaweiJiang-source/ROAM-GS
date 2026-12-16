import json, numpy as np
from series_checkpoint import sha


def save_increment(mapper, out, B):
    # Passive actual occupancy per newly trained step; no renderer, planner or optimization.
    from series_checkpoint import rng

    before = rng()
    v = mapper.voxel_map
    d = out / "voxel_incremental"
    d.mkdir(exist_ok=True)
    if not (d / "GRID.npz").exists():
        np.savez_compressed(
            d / "GRID.npz",
            **{k: getattr(v, k).cpu().numpy() for k in ["voxel_centers", "dim", "size", "bbox"]},
        )
    arrays = {
        k: getattr(v, k).detach().cpu().numpy()
        for k in ["voxel_lo", "unexplored_mask", "planning_mask", "roi_mask"]
    }
    arrays.update(
        unknown=v.unknown_mask.cpu().numpy(),
        occupied=v.occ_mask.cpu().numpy(),
        free=v.free_mask.cpu().numpy(),
        frontier=v.frontier_mask.cpu().numpy(),
    )
    np.savez_compressed(d / f"O{B:04d}.npz", **arrays)
    assert before == rng()
    with (d / "INDEX.jsonl").open("a") as f:
        f.write(
            json.dumps(
                dict(
                    B=B,
                    file=f"O{B:04d}.npz",
                    sha256=sha(d / f"O{B:04d}.npz"),
                    rng_unchanged=True,
                    source="actual internal post-update voxel",
                    frontier_definition="free_adjacent_probability_unknown_6_v1",
                    unknown_definition="free_thres < p_occupied < occ_thres",
                    free_threshold=float(v.free_thres),
                    occ_threshold=float(v.occ_thres),
                )
            )
            + "\n"
        )
