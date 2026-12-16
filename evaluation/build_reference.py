"""Create a fixed, offline visible-surface reference for a scene replay."""

import argparse
from pathlib import Path
import sys

import numpy as np

from checkpoint import load, save
from evaluate import sha256
from native import pose_matrix


def unique_cells(points):
    """Keep the first sample per 5 cm cell, including across batch boundaries."""
    cells = np.ascontiguousarray(np.floor(points / 0.05), dtype=np.int32)
    keys = cells.view(np.dtype((np.void, cells.dtype.itemsize * 3))).ravel()
    return points[np.unique(keys, return_index=True)[1]]


def cameras(pf, depth_at, origin, height, count, seed):
    floor = origin["z"] - height
    island = pf.get_island(np.array([origin["x"], floor, -origin["y"]]))
    if island < 0:
        raise ValueError("Start pose lies outside the navigation mesh")
    rng = np.random.default_rng(seed)
    pf.seed(seed)
    pool = []
    for _ in range(max(6000, count * 100)):
        h = np.asarray(pf.get_random_navigable_point())
        if not np.isfinite(h).all() or abs(h[1] - floor) > 0.25 or pf.get_island(h) != island:
            continue
        point = dict(x=float(h[0]), y=float(-h[2]), z=origin["z"])
        depth = depth_at(dict(**point, yaw=0, pitch=89.9))
        y, x = (v // 2 for v in depth.shape)
        center = depth[y - 8 : y + 8, x - 8 : x + 8]
        if np.mean((center > 0.25) & (center < 3.5)) >= 0.8:
            pool.append([point["x"], point["y"]])
        if len(pool) >= max(600, count * 3):
            break
    if len(pool) < count:
        raise ValueError(f"Only {len(pool)} eligible indoor positions on the start floor")
    pool = np.asarray(pool)
    print(f"Sampling {count} positions from {len(pool)} indoor candidates", flush=True)
    selected = [int(rng.integers(len(pool)))]
    distances = np.full(len(pool), np.inf)
    for _ in range(count - 1):
        distances = np.minimum(distances, np.linalg.norm(pool - pool[selected[-1]], axis=1))
        distances[selected] = -1
        selected.append(int(distances.argmax()))
    for idx in selected:
        yaw = int(rng.integers(12)) * 30
        x, y = map(float, pool[idx])
        for j in range(4):
            yield dict(x=x, y=y, z=origin["z"], yaw=(yaw + j * 90) % 360, pitch=0)


def backproject(poses, depth_at, k, resolution):
    h, w = resolution
    v, u = np.mgrid[0:h:4, 0:w:4]
    rays = np.stack(
        [((u + 0.5) / w - k[0, 2]) / k[0, 0], ((v + 0.5) / h - k[1, 2]) / k[1, 1], np.ones_like(u)],
        -1,
    )
    surface = np.empty((0, 3), dtype=np.float32)
    batch = []
    for i, pose in enumerate(poses, 1):
        d = depth_at(pose)[::4, ::4]
        valid = np.isfinite(d) & (d > 0)
        m = pose_matrix(pose)
        xyz = rays[valid] * d[valid, None]
        batch.append((xyz @ m[:3, :3].T + m[:3, 3]).astype(np.float32))
        if len(batch) == 128 or i == len(poses):
            surface = unique_cells(np.concatenate([surface] + batch))
            batch.clear()
            if i % 512 == 0:
                print(f"{i}/{len(poses)} reference views", flush=True)
    if not len(surface):
        raise ValueError("No visible reference points")
    return surface


def build(run, output, positions, seed):
    import habitat_sim
    import quaternion
    from omegaconf import OmegaConf

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "native" / "ActiveGS"))
    from simulator import get_simulator

    target = output / "reference_surface.npy"
    if positions < 1 or target.exists() or (output / "reference.json").exists():
        raise ValueError("Use a positive position count and a new reference directory")
    cfg = OmegaConf.load(run / "CONFIG.json")
    settings = load(run / "RUN_IDENTITY.json")
    if (
        cfg.scene.scene_name != settings["scene"]["scene_name"]
        or not cfg.simulator.sensor.normalize
    ):
        raise ValueError("Expected matching scene settings and normalized intrinsics")
    cfg.simulator.sensor.sensor_type = ["depth"]
    wrapper = get_simulator(cfg)
    sim = wrapper.sim
    try:
        options = habitat_sim.NavMeshSettings()
        options.set_defaults()
        options.agent_radius = cfg.scene.get("navmesh_agent_radius", 0.2)
        options.agent_height = cfg.scene.get("navmesh_agent_height", 1.5)
        if not sim.recompute_navmesh(sim.pathfinder, options, True):
            raise RuntimeError("Navigation mesh recomputation failed")

        def depth_at(pose):
            m = wrapper._active_to_habitat @ pose_matrix(pose)
            rotation = quaternion.from_rotation_matrix(m[:3, :3] @ np.diag([1, -1, -1]))
            sim.get_agent(0).set_state(habitat_sim.agent.AgentState(m[:3, 3], rotation))
            return sim.get_sensor_observations()["depth"]

        poses = list(
            cameras(
                sim.pathfinder,
                depth_at,
                settings["initial_pose"],
                cfg.scene.get("camera_height", 1.5),
                positions,
                seed,
            )
        )
        surface = backproject(poses, depth_at, np.asarray(wrapper.intrinsic), wrapper.resolution)
    finally:
        sim.close()
    output.mkdir(parents=True, exist_ok=True)
    np.save(target, surface)
    save(
        output / "reference.json",
        dict(
            scene=cfg.scene.scene_name,
            kind="offline_replay",
            seed=seed,
            positions=positions,
            poses=poses,
            voxel_m=0.05,
            floor_tolerance_m=0.25,
            stride=4,
            points=len(surface),
            reference_surface_sha256=sha256(target),
        ),
    )
    print(f"Saved {len(surface)} points to {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--positions", type=int, default=1600)
    parser.add_argument("--seed", type=int, default=20260921)
    build(**vars(parser.parse_args()))
