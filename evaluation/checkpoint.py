"""Evaluate one exact post-update checkpoint using only its observation prefix."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace


from evaluate import fuse, geometry, score_views, sha256


def load(file):
    return json.loads(file.read_text())


def save(file, data):
    temp = file.with_suffix(".partial")
    temp.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
    temp.replace(file)


def evaluate(args):
    n = args.views
    cp = args.run / "checkpoints" / f"O{n:04d}"
    source = cp / "CHECKPOINT.json"
    if (cp / "READY").read_text().strip() != sha256(source):
        raise ValueError("Incomplete checkpoint or incorrect manifest digest")
    manifest = load(source)
    model = cp / "final_snapshot" / "model.pt"
    if any(
        manifest[k] != expected
        for k, expected in [
            ("actual_O", n),
            ("actual_B", n),
            ("actual_U", 10 * n),
            ("rng_unchanged", True),
            ("heldout_used_online", False),
            ("model_sha256", sha256(model)),
        ]
    ):
        raise ValueError("Expected an intact 10-update checkpoint with O = B")
    for filename in ["TIMELINE.json", "RUN_IDENTITY.json", "OPTIMIZER_ADMISSIONS.jsonl"]:
        if sha256(cp / filename) != manifest["files"][filename]:
            raise ValueError(f"Modified checkpoint file {filename}")
    settings = load(cp / "RUN_IDENTITY.json")
    timeline = load(cp / "TIMELINE.json")
    if len(timeline) != n or any(
        r["accepted"] != i or r["optimizer_steps"] != 10 * i for i, r in enumerate(timeline, 1)
    ):
        raise ValueError("Noncontiguous observation or optimizer history")
    split = load(args.test_views)
    if split["scene"] != settings["scene"]["scene_name"]:
        raise ValueError("Model and evaluation cameras are from different scenes")
    reference = args.reference_root / "reference_surface.npy"
    if sha256(reference) != split["reference_surface_sha256"]:
        raise ValueError("Geometry reference does not match the camera registration")
    observations = args.run / "observations"
    for i, row in enumerate(timeline):
        file = observations / f"{i:05d}.npz"
        if row["observation"]["sha256"] != sha256(file):
            raise ValueError(f"Incorrect observation at O={i + 1}")
    if args.gpu_memory_fraction is not None:
        import torch

        torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction)
    args.output.mkdir(parents=True, exist_ok=True)
    summary_file = args.output / "summary.json"
    if summary_file.exists():
        raise FileExistsError(f"Output already exists: {summary_file}")
    if args.geometry_only:
        rgb = dict(
            view_count=0,
            mean={},
            model_sha256=manifest["model_sha256"],
            registration_sha256=sha256(args.test_views),
        )
    else:
        print(f"Rendering {split['count']} test views from O={n}", flush=True)
        rgb = score_views(
            SimpleNamespace(
                model=model,
                first_observation=observations / "00000.npz",
                test_views=args.test_views,
                reference_root=args.reference_root,
                subset=None,
                perceptual=args.perceptual,
            )
        )
        save(args.output / "rgb.json", rgb)
        print("RGB", rgb["mean"], flush=True)
    mesh = args.output / "mesh.ply"
    fuse(SimpleNamespace(model=model, observations=observations, count=n, output=mesh))
    geo = geometry(SimpleNamespace(reference=reference, mesh=mesh, samples=500000, seed=271828))
    save(args.output / "geometry.json", geo)
    summary = dict(
        scene=split["scene"],
        seed=settings["seed"],
        mode=settings.get("mode", "reference"),
        O=n,
        B=n,
        U=manifest["actual_U"],
        held_out=rgb["view_count"],
        wall_seconds=timeline[-1]["wall_seconds"],
        first_capture_s=timeline[0]["wall_seconds"],
        path_m=timeline[-1]["path_m"],
        gaussians=timeline[-1]["gaussians"],
        **rgb["mean"],
        **geo,
        model_sha256=rgb["model_sha256"],
        registration_sha256=rgb["registration_sha256"],
    )
    save(summary_file, summary)
    if not args.keep_mesh:
        mesh.unlink()
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["run", "test-views", "reference-root", "output"]:
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--views", type=int, required=True)
    scoring = parser.add_mutually_exclusive_group()
    scoring.add_argument("--perceptual", action="store_true")
    scoring.add_argument(
        "--geometry-only",
        action="store_true",
        help="Skip held-out image rendering for intermediate coverage measurements",
    )
    parser.add_argument("--keep-mesh", action="store_true")
    parser.add_argument("--gpu-memory-fraction", type=float)
    args = parser.parse_args()
    if args.views < 1:
        parser.error("Expected a positive capture count")
    if args.gpu_memory_fraction is not None and not 0 < args.gpu_memory_fraction <= 1:
        parser.error("Expected a GPU allocator fraction in (0, 1]")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Choose a new or empty output directory")
    print(json.dumps(evaluate(args), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
