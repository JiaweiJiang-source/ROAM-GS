"""Render a matched yaw sweep from fixed, registered cameras in two final maps."""

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from evaluate import registration, sha256
from native import Renderer, pose_matrix
from replay import encode, load, model_file
from saved_views import select_views


def sweep(half_angle, count):
    """Start and end at rest. Pause at the registered view near the middle."""
    if count < 7 or not 0 < half_angle <= 90:
        raise ValueError("Use at least seven frames and a half-angle in (0, 90]")
    t = np.linspace(-1, 1, count)
    u = np.clip((np.abs(t) - 0.08) / 0.92, 0, 1)
    return -half_angle * np.sign(t) * (u * u * (3 - 2 * u))


def source(run, views, scene):
    model = model_file(run, views)
    cp = model.parents[1]
    meta = cp / "CHECKPOINT.json"
    if (cp / "READY").read_text().strip() != sha256(meta):
        raise ValueError("Checkpoint is incomplete")
    manifest = load(meta)
    identity = cp / "RUN_IDENTITY.json"
    if manifest["files"]["RUN_IDENTITY.json"] != sha256(identity):
        raise ValueError("Checkpoint identity changed")
    settings = load(identity)
    if settings["scene"]["scene_name"] != scene:
        raise ValueError("Registered camera is in a different scene")
    if (manifest["actual_O"], manifest["actual_B"], manifest["actual_U"]) != (views, views, 10 * views):
        raise ValueError("Expected a full 10-update checkpoint")
    if manifest["model_sha256"] != sha256(model):
        raise ValueError("Model checksum does not match the checkpoint")
    with np.load(run / "observations" / "00000.npz", allow_pickle=False) as first:
        h, w = first["rgb"].shape[:2]
        k = first["K"] / np.array([[w] * 3, [h] * 3, [1] * 3])
    info = dict(mode=settings["mode"], seed=settings["seed"], model_sha256=manifest["model_sha256"])
    return model, k, info


def frames(models, cameras, indices, width, k, angles, labels, scene, views):
    import cv2

    cv2.setNumThreads(1)
    gap = 8
    top, bottom = 62, 68
    frame = np.full((width + top + bottom, 2 * width + gap, 3), 255, np.uint8)
    ink = (19, 40, 58)
    teal = (9, 119, 105)
    font = cv2.FONT_HERSHEY_SIMPLEX

    def text(x, y, value, size=0.8, colour=ink):
        cv2.putText(frame, value, (x, y), font, size, colour, 2, cv2.LINE_AA)

    for index in indices:
        frame.fill(255)
        text(23, 40, "ROAM-GS    /    " + scene + "    /    O" + str(views), 0.74)
        text(frame.shape[1] - 253, 40, f"VIEW   {index:04d}", 0.78, teal)
        for j, label in enumerate(labels):
            x = j * (width + gap)
            text(x + 22, width + top + 42, label, 0.91, ink if not j else teal)
        for i, offset in enumerate(angles):
            pose = pose_matrix(dict(cameras[index], yaw=cameras[index]["yaw"] + offset))
            for j, model in enumerate(models):
                x = j * (width + gap)
                rgb, _, _ = model.render(pose, k, (width, width))
                frame[top : top + width, x : x + width] = np.rint(rgb * 255).astype(np.uint8)
            frame[-5:] = (227, 235, 237)
            frame[-5:, : round(frame.shape[1] * (i + 1) / len(angles))] = teal
            yield frame


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True, help="Newer run (right)")
    p.add_argument("--compare", type=Path, required=True, help="Previous run (left)")
    p.add_argument("--test-views", type=Path, required=True)
    p.add_argument(
        "--indices", type=int, nargs="+", required=True, help="Registered original_index values"
    )
    p.add_argument("--views", type=int, help="Saved capture count (default: latest shared checkpoint)")
    p.add_argument("--width", type=int, default=768)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--seconds", type=float, default=4.5, help="Duration per selected camera")
    p.add_argument("--half-angle", type=float, default=22.0)
    p.add_argument("--gpu-memory-fraction", type=float, default=0.2)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    try:
        args.views = select_views(args.run, args.views, args.compare)
    except ValueError as error:
        p.error(str(error))
    if args.width < 640 or args.width % 2 or args.fps < 1:
        p.error("Use an even width >=640 and positive observation and frame counts")
    if not 0 < args.gpu_memory_fraction <= 1 or not 0 < args.seconds < float("inf"):
        p.error("Invalid GPU memory fraction or duration")
    path = args.output
    info = path.with_suffix(".json")
    if path.suffix != ".mp4" or path.exists() or info.exists():
        p.error("Use a new .mp4 path with space for a matching .json file")
    scene, registered = registration(args.test_views, None, None)
    cameras = {x["original_index"]: x["pose"] for x in registered}
    if any(j not in cameras for j in args.indices):
        p.error("A requested original_index is missing from the registration")
    angles = sweep(args.half_angle, round(args.seconds * args.fps))
    sources = [source(run, args.views, scene) for run in (args.compare, args.run)]
    if not np.allclose(sources[0][1], sources[1][1]):
        p.error("Compared cameras do not match")
    k = sources[0][1] * np.array([[args.width] * 3, [args.width] * 3, [1] * 3])
    import torch

    torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction)
    torch.set_num_threads(1)
    models = [Renderer(s[0]) for s in sources]
    labels = ["Previous run", "Current run"]
    stream = frames(models, cameras, args.indices, args.width, k, angles, labels, scene, args.views)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        temp = Path(folder) / path.name
        size = encode(stream, temp, args.fps)
        manifest = dict(
            scene=scene,
            views=args.views,
            panels=[s[2] for s in sources],
            registration_sha256=sha256(args.test_views),
            indices=args.indices,
            yaw_offsets_deg=angles.tolist(),
            frames=len(angles) * len(args.indices),
            fps=args.fps,
            size=size,
        )
        temp.replace(path)
        info.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
