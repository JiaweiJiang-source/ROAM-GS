"""Run ROAM-GS against a local Habitat scene."""

import argparse
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
DEFAULT_VIEWS = 300
CHECKPOINT_INTERVAL = 25
DATA_HOME = ROOT / "data"
DATA_DIRS = {"hssd": "hssd", "hm3d": "hm3d/val", "replica": "replica"}
PROTOCOLS = {"paper10": 10, "legacy20": 20, "replica10": 10}


def parse_args(add_experiment_options=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    scenes = parser.add_mutually_exclusive_group(required=True)
    scenes.add_argument("--scene", help="Scene ID (filename stem in configs/scenes/)")
    scenes.add_argument(
        "--scene-config", type=Path, help="Custom JSON file using the schema in configs/scenes/"
    )
    parser.set_defaults(protocol=None, variant="full")
    if add_experiment_options is not None:
        add_experiment_options(parser)
    parser.add_argument(
        "--data-root",
        type=Path,
        help="Override the dataset directory under data/ for this scene",
    )
    parser.add_argument("--output", type=Path, required=True, help="New run directory")
    parser.add_argument(
        "--views", type=int,
        help=f"RGB-D captures ({DEFAULT_VIEWS} for HSSD/HM3D, registered budget for Replica)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        help="Random seed (default 23). The registered initial pose is fixed.",
    )
    parser.add_argument(
        "--checkpoints",
        type=int,
        nargs="+",
        metavar="O",
        help=(
            f"Override the snapshot schedule. HSSD/HM3D at O{DEFAULT_VIEWS} saves every "
            f"{CHECKPOINT_INTERVAL} captures. Other HSSD/HM3D budgets save O100 and O300 "
            "when reached. The final capture is always saved for 10-update protocols."
        ),
    )
    parser.add_argument(
        "--wall-seconds",
        type=float,
        default=172800,
        help="Maximum run duration in seconds (default 172800)",
    )
    parser.add_argument(
        "--gpu-memory-fraction",
        type=float,
        help="Optional limit for the PyTorch allocator on a shared GPU (0, 1]",
    )
    parser.add_argument(
        "--check-data",
        action="store_true",
        help="Check the registration and declared file paths, then print settings without starting Habitat",
    )
    args = parser.parse_args()
    if (args.views is not None and args.views < 1) or not 0 < args.wall_seconds < float("inf"):
        parser.error("--views and --wall-seconds must be finite and positive")
    if args.seed is not None and not 0 <= args.seed < 2**32:
        parser.error("--seed must be between 0 and 2**32 - 1")
    if args.gpu_memory_fraction is not None and not 0 < args.gpu_memory_fraction <= 1:
        parser.error("--gpu-memory-fraction must be in (0, 1]")
    if args.scene_config:
        spec_path = args.scene_config.expanduser().resolve()
    else:
        registered = {p.stem: p for p in (ROOT / "configs" / "scenes").glob("*.json")}
        if args.scene not in registered:
            parser.error(f"unknown scene {args.scene!r}. Use a filename stem from configs/scenes/")
        spec_path = registered[args.scene]
    try:
        spec = json.loads(spec_path.read_text())
        if not isinstance(spec, dict):
            parser.error("A scene registration must be a JSON object")
        scene = dict(spec["scene"])
        replica = spec.get("source_protocol") == "replica10"
        if args.protocol is None:
            args.protocol = "replica10" if replica else "paper10"
        if (args.protocol == "replica10") != replica:
            parser.error("The requested protocol does not match the scene registration")
        if args.protocol != "paper10" and args.variant != "full":
            parser.error("Only paper10 has registered ablation variants")
        standard_run = args.protocol == "paper10" and args.variant == "full"
        if args.data_root is None:
            dataset = str(scene.get("scene_name", "")).partition("/")[0]
            if dataset not in DATA_DIRS:
                parser.error("Set --data-root for a custom dataset")
            args.data_root = DATA_HOME / DATA_DIRS[dataset]
        initial_pose = spec["initial_pose"]
        for name in ("x", "y", "z", "yaw", "pitch"):
            if name == "pitch" and name not in initial_pose:
                continue
            value = initial_pose[name]
            if type(value) not in (float, int) or not math.isfinite(value):
                parser.error(f"initial_pose.{name} must be a finite number")
        seed = spec.get("legacy_seed", spec["seed"]) if args.protocol == "legacy20" else spec["seed"]
        if args.seed is not None:
            seed = args.seed
        if type(seed) is not int or not 0 <= seed < 2**32:
            parser.error("Expected a valid uint32 seed in the registration")
        if args.views is None:
            args.views = spec.get("registered_views", DEFAULT_VIEWS if standard_run else 500)
        if type(args.views) is not int or args.views < 1:
            parser.error("Expected a positive integer view budget")
        if args.checkpoints is not None:
            if args.protocol == "legacy20":
                parser.error("--checkpoints requires a 10-update protocol")
            if any(n < 1 or n > args.views for n in args.checkpoints):
                parser.error("--checkpoints must lie within 1..views")
        stage = dict(spec["stage"]) if "stage" in spec else None
        if args.protocol == "replica10":
            if stage is None or spec.get("replica_planner") not in ("full", "refine_v2"):
                parser.error("Replica requires a stage and a full or refine_v2 replica_planner")
            registered = spec.get("registered_checkpoints")
            if not isinstance(registered, list) or any(type(n) is not int or n < 1 for n in registered):
                parser.error("registered_checkpoints must be a list of positive capture numbers")
        elif stage is not None:
            parser.error("A stage registration needs source_protocol replica10")
        asset_fields = ["mesh_path"]
        if "scene_dataset_config" in scene:
            asset_fields.append("scene_dataset_config")
        elif stage is None:
            asset_fields.append("scene_id")
        for field in asset_fields:
            path = (args.data_root.expanduser() / scene[field]).resolve()
            if not path.is_file():
                parser.error(f"{field} does not exist: {path}")
            scene[field] = str(path)
        if stage is not None:
            for field in (
                "render_asset",
                "semantic_descriptor_filename",
                "semantic_asset",
                "nav_asset",
            ):
                asset = (args.data_root.expanduser() / stage[field]).resolve()
                if not asset.is_file():
                    parser.error(f"{field} does not exist: {asset}")
                stage[field] = str(asset)
    except (OSError, OverflowError, ValueError, TypeError, KeyError) as error:
        parser.error(f"invalid scene file {spec_path}: {error}")
    args.output = args.output.expanduser().resolve()
    settings = dict(
        scene=scene,
        initial_pose=initial_pose,
        seed=int(seed),
        protocol=args.protocol,
        # Preserve the recording schema used by evaluation and older replays.
        mode="room-route" if standard_run else "reference",
        gpu_memory_fraction=args.gpu_memory_fraction,
        optimizer_steps=PROTOCOLS[args.protocol],
        registration=str(spec_path),
        registration_origin=spec.get("source_protocol"),
        views=args.views,
        depth_range_m=[0.0, 5.0] if args.protocol == "legacy20" else [0.1, 5.0],
    )
    if args.protocol == "paper10":
        if standard_run and args.views == DEFAULT_VIEWS:
            settings["checkpoints"] = list(range(CHECKPOINT_INTERVAL, args.views, CHECKPOINT_INTERVAL)) + [args.views]
        else:
            settings["checkpoints"] = [n for n in (100, 300) if n < args.views] + [args.views]
    if stage is not None:
        scene["scene_id"] = str(args.output / "scene.stage_config.json")
        settings.update(
            stage=stage,
            replica_planner=spec["replica_planner"],
            checkpoints=sorted({n for n in registered if n < args.views} | {args.views}),
        )
    if args.checkpoints is not None:
        settings["checkpoints"] = sorted(set(args.checkpoints + [args.views]))
    if args.check_data:
        print(json.dumps({**settings, "variant": args.variant}, indent=2))
        parser.exit()
    if args.output.exists():
        parser.error(f"output directory already exists: {args.output}")
    return args, settings


def main(add_experiment_options=None):
    args, settings = parse_args(add_experiment_options)
    if os.environ.get("PYTHONHASHSEED") != str(settings["seed"]):
        env = dict(os.environ, PYTHONHASHSEED=str(settings["seed"]))
        os.execve(sys.executable, [sys.executable, str(Path(sys.argv[0]).resolve()), *sys.argv[1:]], env)
    # Set numerical-library and mission options before importing the native runtime.
    os.environ.update(
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        MAGNUM_LOG="quiet",
        HABITAT_SIM_LOG="quiet",
        BASELINE_SEED=str(settings["seed"]),
        OBSERVATION_BUDGET=str(args.views),
        MISSION_SECONDS=str(args.wall_seconds),
        QUALIFICATION_OBSERVATIONS="0",
        R1_UAV_POLICY_OFFSET="0",
        R1_UAV_QUALIFICATION_PHASE="off",
        SERIES_CHECKPOINTS=json.dumps(
            settings.get("checkpoints", [args.views] if args.protocol == "paper10" else [])
        ),
    )
    for directory in (ROOT / "native" / "ActiveGS", ROOT / "tools", ROOT / "roamgs"):
        sys.path.insert(0, str(directory))
    if args.variant != "full":
        sys.path.insert(0, str(ROOT / "roamgs" / "variants" / args.variant))
    if settings.get("replica_planner") == "refine_v2":
        sys.path.insert(0, str(ROOT / "roamgs" / "replica_v2"))
    from collector import collect

    collect(args, settings)


if __name__ == "__main__":
    main()
