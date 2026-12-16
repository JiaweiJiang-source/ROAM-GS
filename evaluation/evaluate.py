"""Evaluate and export ROAM-GS maps. See docs/data-and-evaluation.md."""

import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

import numpy as np

from metrics import ImageMetrics, read_rgb, sample_surface, surface_metrics
from native import Renderer, fuse, pose_matrix, write_splats


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def registration(path, subset, reference_root):
    manifest = json.loads(path.read_text())
    views = manifest["views"]
    indices = [v["original_index"] for v in views]
    if not views or len(set(indices)) != len(views) or len(views) != manifest["count"]:
        raise ValueError("Invalid registration count or duplicate camera identifiers")
    camera_hash = manifest.get("camera_sha256")
    if (
        reference_root is not None
        and camera_hash
        and sha256(reference_root / "cameras.json") != camera_hash
    ):
        raise ValueError("Reference camera file differs from the registered camera source")
    if subset:
        split = json.loads(subset.read_text())
        ix = split["zero_based_registered_indices"]
        if split["source_camera_sha256"] != camera_hash or split["source_count"] != len(views):
            raise ValueError("Subset registration and source camera file do not match")
        if (
            len(ix) != split["count"]
            or len(set(ix)) != len(ix)
            or not ix
            or min(ix) < 0
            or max(ix) >= len(views)
        ):
            raise ValueError("Invalid registered subset indices")
        views = [views[i] for i in ix]
    return manifest["scene"], views


@contextmanager
def rgb_source(args, scene, intrinsic):
    if args.reference_root:

        def cached(view):
            return read_rgb(args.reference_root / "references" / f"{view['original_index']:03}.npz")

        yield cached
        return
    from omegaconf import OmegaConf
    from simulator import get_simulator
    import torch

    cfg = OmegaConf.load(args.habitat_config)
    if cfg.scene.scene_name != scene:
        raise ValueError(f"Config scene {cfg.scene.scene_name} differs from registered scene {scene}")
    simulator = get_simulator(cfg)
    try:
        height, width = simulator.resolution
        k = np.asarray(simulator.intrinsic) * np.array([[width] * 3, [height] * 3, [1] * 3])
        if not np.allclose(k, intrinsic, rtol=1e-4):
            raise ValueError("Habitat intrinsics differ from the run's stored camera intrinsics")

        def rendered(view):
            frame = simulator.simulate(torch.from_numpy(pose_matrix(view["pose"])), require_gt=True)
            return frame["rgb"].permute(1, 2, 0).cpu().numpy()

        yield rendered
    finally:
        simulator.sim.close()


def score_views(args):
    scene, views = registration(args.test_views, args.subset, args.reference_root)
    renderer = Renderer(args.model)
    with np.load(args.first_observation, allow_pickle=False) as obs:
        intrinsic = obs["K"]
        shape = obs["rgb"].shape[:2]
    metric = ImageMetrics(args.perceptual, "cuda")
    rows = []
    with rgb_source(args, scene, intrinsic) as target:
        for view in views:
            prediction, _, _ = renderer.render(pose_matrix(view["pose"]), intrinsic, shape)
            rows.append({"view": view["original_index"], **metric.score(prediction, target(view))})
    return {
        **summary(rows),
        "model_sha256": sha256(args.model),
        "reference_source": "registered_cache" if args.reference_root else "regenerated_habitat",
        "registration_sha256": sha256(args.test_views),
        "subset_sha256": sha256(args.subset) if args.subset else None,
    }


def summary(rows):
    if not rows:
        raise ValueError("No RGB pairs to score")
    keys = [key for key in rows[0] if key != "view"]
    return {
        "view_count": len(rows),
        "mean": {key: float(np.mean([r[key] for r in rows])) for key in keys},
        "per_view": rows,
    }


def images_by_name(directory):
    files = sorted(
        p for p in directory.iterdir() if p.suffix.lower() in (".npz", ".png", ".jpg", ".jpeg")
    )
    files_by_id = {p.stem: p for p in files}
    if len(files_by_id) != len(files):
        raise ValueError(f"Duplicate frame stems in {directory}")
    return files_by_id


def score_images(args):
    pred = images_by_name(args.predictions)
    gt = images_by_name(args.ground_truth)
    if pred.keys() != gt.keys():
        raise ValueError("Prediction and ground truth frame identifiers differ")
    metric = ImageMetrics(args.perceptual)
    return summary(
        [{"view": key, **metric.score(read_rgb(pred[key]), read_rgb(gt[key]))} for key in sorted(gt)]
    )


def geometry(args):
    reference = np.load(args.reference, allow_pickle=False)
    if args.mesh:
        points = sample_surface(args.mesh, args.samples, args.seed)
    else:
        points = np.load(args.points, allow_pickle=False)
    return {
        **surface_metrics(points, reference),
        "reconstruction_points": len(points),
        "reference_points": len(reference),
        "reference_sha256": sha256(args.reference),
        "mesh_sample_seed": args.seed if args.mesh else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    views = commands.add_parser(
        "views", help="Render a native checkpoint at registered held-out cameras and score RGB"
    )
    for flag in ("model", "first-observation", "test-views"):
        views.add_argument("--" + flag, type=Path, required=True)
    target = views.add_mutually_exclusive_group(required=True)
    target.add_argument(
        "--reference-root", type=Path, help="Registered reference directory containing cameras.json"
    )
    target.add_argument(
        "--habitat-config", type=Path, help="Regenerate reference RGB using this run's CONFIG.json"
    )
    views.add_argument("--subset", type=Path, help="Optional indices into a full camera manifest")
    views.set_defaults(func=score_views)
    images = commands.add_parser("images", help="Score matched pre-rendered images on CPU")
    images.add_argument("--predictions", type=Path, required=True)
    images.add_argument("--ground-truth", type=Path, required=True)
    images.set_defaults(func=score_images)
    mesh = commands.add_parser(
        "geometry", help="Compare a mesh or sampled surface to aligned reference points"
    )
    source = mesh.add_mutually_exclusive_group(required=True)
    source.add_argument("--mesh", type=Path)
    source.add_argument("--points", type=Path)
    mesh.add_argument("--reference", type=Path, required=True)
    mesh.add_argument("--samples", type=int, default=500000)
    mesh.add_argument("--seed", type=int, default=271828)
    mesh.set_defaults(func=geometry)
    for cmd in (views, images):
        cmd.add_argument(
            "--perceptual", action="store_true", help="Also compute SSIM and normalized AlexNet LPIPS"
        )
    for cmd in (views, images, mesh):
        cmd.add_argument("--output", type=Path, help="Write JSON to a new file (default stdout)")
    tsdf = commands.add_parser(
        "fuse", help="Fuse checkpoint predictions at measured camera poses into a triangle mesh"
    )
    tsdf.add_argument("--observations", type=Path, required=True)
    tsdf.add_argument("--count", type=int, help="Captures through this checkpoint (default all files)")
    splats = commands.add_parser("ply", help="Export native surfel attributes as a Gaussian PLY")
    for cmd in (tsdf, splats):
        cmd.add_argument("--model", type=Path, required=True)
        cmd.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output is not None:
        if args.output.exists():
            parser.error(f"Output already exists: {args.output}")
        args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.action == "fuse":
        fuse(args)
    elif args.action == "ply":
        write_splats(args.model, args.output)
    else:
        report = json.dumps(args.func(args), indent=2, allow_nan=False)
        if args.output is None:
            print(report)
        else:
            with args.output.open("x") as f:
                f.write(report + "\n")


if __name__ == "__main__":
    main()
