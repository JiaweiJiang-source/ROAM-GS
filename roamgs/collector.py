"""Online posed RGB-D acquisition, Gaussian mapping, and post-update surface feedback."""

import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np

NATIVE = Path(__file__).resolve().parents[1] / "native" / "ActiveGS"


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def camera_matrix(pose):
    yaw, pitch = np.deg2rad([pose["yaw"], pose.get("pitch", 0)])
    forward = np.array(
        [math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch)]
    )
    right = np.array([math.sin(yaw), -math.cos(yaw), 0])
    c2w = np.eye(4, dtype=np.float32)
    c2w[:3, :3] = np.stack([right, np.cross(forward, right), forward], axis=1)
    c2w[:3, 3] = [pose[key] for key in ("x", "y", "z")]
    return c2w


def collect(args, settings):
    start = time.time()
    os.environ["TASK_MISSION_START_MONOTONIC"] = str(time.monotonic())
    import torch
    from omegaconf import OmegaConf
    from PIL import Image
    from mapping import get_mapper
    from simulator import get_simulator
    from utils.common import MissionRecorder
    from utils.operations import GaussianRenderer
    from uav_planner import make_planner
    from fast_planner import install as install_fast_planner
    from quality_mapping import install as install_quality_feedback
    from timing_probe import install as install_timing_probe
    from threshold_hooks import finalize_all, gaussian_payload, save_snapshot
    from series_checkpoint import capture
    from resume_state import durable_runtime
    from voxel_increment import save_increment

    seed = settings["seed"]
    inspect_rooms = settings["mode"] == "room-route"
    compact = inspect_rooms
    checkpoints = set(settings.get("checkpoints", []))
    updates = settings["optimizer_steps"]
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    if "stage" in settings:
        write_json(out / "scene.stage_config.json", settings["stage"])
    mission = None
    if args.protocol == "legacy20":
        from mission_runtime import Mission

        mission = Mission("roam", out)
    torch.set_num_threads(1)
    if args.gpu_memory_fraction is not None:
        torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cfg = OmegaConf.create(
        {
            name: OmegaConf.load(NATIVE / "config" / name / filename)
            for name, filename in [
                ("mapper", "incremental.yaml"),
                ("planner", "confidence.yaml"),
                ("simulator", "habitat.yaml"),
            ]
        }
    )
    cfg.scene = settings["scene"]
    cfg.planner.init_pose = camera_matrix(settings["initial_pose"]).tolist()
    cfg.mapper.gaussian_map.optimization_steps = updates
    cfg.mapper.headless_fast = compact
    cfg.mapper.gaussian_map.fast_counts = compact
    if inspect_rooms:
        # Add surfels to visible high-residual texture as well as depth gaps.
        # Keep ten updates, using two recent views and up to four older ones.
        cfg.mapper.gaussian_map.error_thres = 0.055
        cfg.mapper.gaussian_map.optimizer.harmonic_lr = 0.001
        cfg.mapper.gaussian_map.sampler.batch_size = 6
        cfg.mapper.gaussian_map.sampler.active_size = 2
    cfg.simulator.sensor.depth_range = settings["depth_range_m"]
    if args.protocol == "legacy20":
        cfg.simulator.sensor.legacy_open_interval = True
    write_json(out / "CONFIG.json", OmegaConf.to_container(cfg, resolve=True))
    write_json(
        out / "RUN_IDENTITY.json",
        {
            **settings,
            "wall_seconds": args.wall_seconds,
            "views": args.views,
            "variant": args.variant,
            "optimizer_steps_per_frame": updates,
        },
    )
    simulator = get_simulator(cfg)
    simulate = simulator.simulate
    simulate_count = 0

    def traced_simulate(pose, *pargs, **kwargs):
        nonlocal simulate_count
        result = simulate(pose, *pargs, **kwargs)
        requested = pose.detach().cpu().numpy() if hasattr(pose, "detach") else np.asarray(pose)
        record = dict(
            index=simulate_count,
            requested_pose=requested.tolist(),
            returned_pose=result["extrinsic"].detach().cpu().numpy().tolist(),
            capture_only=True,
            intermediate_flight_simulated=False,
        )
        with (out / "ACTUAL_SIMULATOR_CALLS.jsonl").open("a") as handle:
            handle.write(json.dumps(record) + "\n")
        simulate_count += 1
        return result

    simulator.simulate = traced_simulate
    device = torch.device("cuda")
    mapper = get_mapper(cfg, device)
    planner = make_planner(cfg.planner, device, "R1_UAV", out)
    planner.compact = compact
    planner.inspect_patches = inspect_rooms
    planner.prefer_local = inspect_rooms
    planner.explore = inspect_rooms
    if inspect_rooms:
        from room import RoomCheck
        from route_cost import RouteHistory

        planner.room_check = RoomCheck()
        planner.check_return = True
        planner.routes = RouteHistory(args.views)
    rows = []
    write_json(
        out / "UAV_IDENTITY.json",
        dict(
            arm="R1_UAV", pitch_choices=[-60, 0, 60], roll=0, xyz_motion=True, endpoint_rgbd_only=True
        ),
    )
    native_plan = planner.plan

    def plan(maps, sim, recorder):
        if not planner.init:
            planner.init = True
            path = planner.pose[None].clone()
            if recorder is not None:
                recorder.update_time("planning", 0.0)
                recorder.update_time("flight", 0.0)
                recorder.update_path(path, 0.0)
            return path
        path = native_plan(maps, sim, recorder)
        if mission:
            mission.path(path, "ROAM_checked_path_endpoints_only_physically_simulated")
        return path

    planner.plan = plan
    write_json(
        out / "STATUS.json",
        dict(status="initializing", pid=os.getpid(), budget=args.views, accepted=0, started=start),
    )

    class Recorder(MissionRecorder):
        @property
        def is_alive(self):
            if mission:
                return mission.alive()
            return (
                len(self.camera_params_list) < args.views
                and time.time() - start < args.wall_seconds
                and float(self.accum_path_length) < 100000
                and super().is_alive
            )

        @property
        def require_record(self):
            return False

        def save_dataframe(self, frame, frame_index):
            super().save_dataframe(frame, frame_index)
            n = len(self.camera_params_list)
            gm = mapper.gaussian_map
            c2w = frame["extrinsic"].detach().cpu().numpy()
            rgb = (
                (frame["rgb"].detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255)
                .round()
                .astype("uint8")
            )
            depth = frame["depth"][0].detach().cpu().numpy()
            intrinsics = frame["intrinsic"].detach().cpu().numpy() * np.array(
                [[512] * 3, [512] * 3, [1] * 3]
            )
            obsdir = out / "observations"
            obsdir.mkdir(exist_ok=True)
            path = obsdir / f"{n - 1:05d}.npz"
            np.savez_compressed(path, rgb=rgb, depth=depth, c2w=c2w, K=intrinsics)
            forward = c2w[:3, 2]
            pose = dict(
                x=float(c2w[0, 3]),
                y=float(c2w[1, 3]),
                z=float(c2w[2, 3]),
                yaw=float(np.rad2deg(np.arctan2(forward[1], forward[0]))),
                pitch=float(np.rad2deg(np.arcsin(np.clip(forward[2], -1, 1)))),
            )
            obs = dict(
                index=n - 1,
                file=str(path),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                pose=pose,
                time=time.time(),
                distance_m=float(self.accum_path_length),
                collisions=None,
                ticks=None,
            )
            with (obsdir / "observations.jsonl").open("a") as handle:
                handle.write(json.dumps(obs) + "\n")
            with torch.no_grad():
                rendered = GaussianRenderer(
                    frame["extrinsic"][None],
                    frame["intrinsic"][None],
                    gm.get_attr(),
                    gm.background_color,
                    (gm.scene_near, gm.scene_far),
                    (512, 512),
                    device,
                ).render_view_all()
                pred = rendered[0][0].detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy()
            planner.observed(frame, pred, rendered[3][0, 0].detach().cpu().numpy())
            if not compact or n in checkpoints:
                frames = out / "frames"
                frames.mkdir(exist_ok=True)
                Image.fromarray(rgb).save(frames / f"{n - 1:04d}_rgb.png")
                Image.fromarray((pred * 255).round().astype("uint8")).save(
                    frames / f"{n - 1:04d}_gs.png"
                )
            actual_u = mission.optimizer_updates if mission else witness.require(n)
            rows.append(
                dict(
                    accepted=n,
                    **({"repair_feedback": planner.quality_outcome} if planner.inspect_patches else {}),
                    observation=obs,
                    world_c2w=c2w.tolist(),
                    gaussians=len(gm.get_means),
                    optimizer_steps=actual_u,
                    wall_seconds=time.time() - start,
                    path_m=float(self.accum_path_length),
                    native_time=dict(self.time_dict),
                )
            )
            if not mission and (not compact or n in checkpoints):
                save_snapshot("ROAM-GS", out, n, gaussian_payload(gm), sparse=compact)
            if not compact and n in (1, 25, 50, args.views):
                self.save_map(gm, f"{n:03}")
                self.save_path()
            if not compact or n in checkpoints or n % 25 == 0:
                write_json(out / "TIMELINE.json", rows)
            write_json(
                out / "STATUS.json",
                dict(
                    status="collecting",
                    pid=os.getpid(),
                    budget=args.views,
                    accepted=n,
                    optimizer_steps=actual_u,
                    updated=time.time(),
                ),
            )
            capture(out, n, mapper.voxel_map, "ROAM-GS", rows=rows)
            if not compact:
                durable_runtime(mapper, planner, self, out, n, actual_u)
                save_increment(mapper, out, n)
            if mission:
                mission.record(obs, c2w, n, n, actual_u, float(self.accum_path_length))
                mission.snapshot(gm, n, n, actual_u)

    if mission:
        mission.voxel_provider = lambda: mapper.voxel_map
        mission.bind_native(mapper)
    rec = Recorder(
        str(out),
        OmegaConf.create(
            dict(
                budget=args.wall_seconds,
                record_interval=args.wall_seconds,
                record_rgbd=not compact,
                record_global_path=True,
            )
        ),
    )
    mapper.load_recorder(rec)
    mapper.load_simulator(simulator)
    mapper.load_planner(planner)
    if mission:
        install_quality_feedback(mapper, planner, out, GaussianRenderer, torch, None)
    else:
        from optimizer_witness import install as install_witness

        witness = install_witness(mapper, out)
    install_fast_planner(planner)
    install_timing_probe(planner, out)
    if not mission:
        install_quality_feedback(mapper, planner, out, GaussianRenderer, torch, None)
    try:
        mapper.run()
        if mission and rows:
            n = len(rows)
            mission.snapshot(mapper.gaussian_map, n, n, mission.optimizer_updates, force=True)
            mission.finish("observation_budget" if n == args.views else "mission_time_limit")
    finally:
        if rows:
            if compact:
                write_json(out / "TIMELINE.json", rows)
            rec.save_map(mapper.gaussian_map, "final")
            rec.save_path()
        simulator.sim.close()

    n = len(rows)
    actual_u = mission.optimizer_updates if mission else witness.require(n)
    if not mission and n != args.views:
        raise RuntimeError(f"Collection stopped at {n} of {args.views} requested views")
    write_json(
        out / "STATUS.json",
        dict(
            status="collection_complete",
            budget=args.views,
            accepted=n,
            optimizer_steps=actual_u,
            budget_satisfied=n == args.views,
            termination="observation_budget" if n == args.views else "mission_time_limit",
            elapsed_s=time.time() - start,
            native_mission_seconds=rec.t_mission,
            path_m=float(rec.accum_path_length),
        ),
    )
    if not mission:
        finalize_all()
