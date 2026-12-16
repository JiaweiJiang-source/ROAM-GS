"""Evaluate the same visible repair cells across native Gaussian checkpoints, offline."""

import argparse
import json
from pathlib import Path

import numpy as np

from evaluate import registration, sha256
from metrics import as_rgb
from native import Renderer, pose_matrix


def load(path):
    return json.loads(path.read_text())


def targets(run, first, last, min_pixels=1024):
    """Use all observed targets, independent of the online gain flag."""
    rows = load(run / "checkpoints" / f"O{last:04d}" / "TIMELINE.json")
    if len(rows) != last:
        raise ValueError("Inconsistent capture count")
    counts = {}
    for n, t in enumerate(rows[first:last], first + 1):
        f = t.get("repair_feedback")
        if not f or not f["observation_attempt"] or f["pixel_count"] < min_pixels:
            continue
        d = load(run / "uav_decisions" / f"{n - 1:04d}.json")
        if (
            f["observed_step"] != n
            or f["decision_step"] != d["step"]
            or d["selected_region_id"] != f["region_id"]
        ):
            raise ValueError("Repair feedback is not paired with the executed decision")
        key = tuple(int(a) for a in d["repair_patch"].split(","))
        counts[key] = counts.get(key, 0) + 1
    if not counts:
        raise ValueError(
            "No eligible repair observations in this interval. Check the run and capture range."
        )
    return counts


def rays(k, shape, stride):
    h, w = shape
    v, u = np.mgrid[:h:stride, :w:stride].astype(np.float32)
    return np.stack(((u + 0.5 - k[0, 2]) / k[0, 0], (v + 0.5 - k[1, 2]) / k[1, 1], np.ones_like(v)), -1)


class Cells:
    """Raster lookup for one-metre world-space patch IDs, including negative coordinates."""

    def __init__(self, keys):
        points = np.array(list(keys), dtype=int)
        self.lo = points.min(0)
        self.shape = points.max(0) + 1 - self.lo
        self.index = np.full(tuple(self.shape), -1, np.int32)
        self.index[tuple((points - self.lo).T)] = np.arange(len(points))

    def lookup(self, cam_rays, depth, pose):
        valid = np.isfinite(depth) & (depth >= 0.1) & (depth <= 5.0)
        ids = np.flatnonzero(valid)
        world = (cam_rays[valid] * depth[valid, None]) @ pose[:3, :3].T + pose[:3, 3]
        cells = np.floor(world).astype(int) - self.lo
        inside = ((cells >= 0) & (cells < self.shape)).all(1)
        hits = self.index[tuple(cells[inside].T)]
        return ids[inside][hits >= 0], hits[hits >= 0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--compare", type=Path, required=True)
    p.add_argument(
        "--targets-from",
        choices=("run", "compare"),
        default="run",
        help="Use the repair cells recorded by --run or freeze those recorded by --compare",
    )
    p.add_argument("--reference-root", type=Path, required=True)
    p.add_argument("--test-views", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--first", type=int, default=150)
    p.add_argument("--last", type=int, default=300)
    p.add_argument("--samples", type=int, default=384)
    p.add_argument("--stride", type=int, default=2)
    p.add_argument("--seed", type=int, default=23)
    p.add_argument("--gpu-memory-fraction", type=float, default=0.2)
    args = p.parse_args()
    scene, views = registration(args.test_views, None, args.reference_root)
    if not 0 < args.first < args.last or not 0 < args.samples <= len(views) or args.stride < 1:
        p.error("Invalid interval, sample count or pixel stride")
    if not 0 < args.gpu_memory_fraction <= 1:
        p.error("Invalid GPU memory fraction")
    cameras = []
    for path in [args.run, args.compare]:
        if load(path / "RUN_IDENTITY.json")["scene"]["scene_name"] != scene:
            raise ValueError("Registration and scene do not match")
        with np.load(path / "observations" / "00000.npz", allow_pickle=False) as a:
            cameras.append(a["K"])
            shape = a["rgb"].shape[:2]
    if not np.allclose(*cameras):
        raise ValueError("Compared cameras do not match")
    k = cameras[0]
    source = args.run if args.targets_from == "run" else args.compare
    keys = targets(source, args.first, args.last)
    table = Cells(keys)
    print("Observed target cells:", len(keys), flush=True)
    import torch

    torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction)
    torch.set_num_threads(1)
    model_paths = {
        label: path / "checkpoints" / f"O{n:04d}" / "final_snapshot" / "model.pt"
        for label, path, n in [
            ("earlier", args.run, args.first),
            ("previous", args.compare, args.last),
            ("current", args.run, args.last),
        ]
    }
    models = {label: Renderer(path) for label, path in model_paths.items()}
    result = dict(
        scene=scene,
        first=args.first,
        last=args.last,
        samples=args.samples,
        stride=args.stride,
        seed=args.seed,
        registration_sha256=sha256(args.test_views),
        targets_from=args.targets_from,
        models={k: sha256(v) for k, v in model_paths.items()},
    )
    sample = np.sort(np.random.default_rng(args.seed).choice(len(views), args.samples, replace=False))
    args.output.mkdir(parents=True, exist_ok=False)
    pixel_rays = rays(k, shape, args.stride)
    rows = []
    total = np.zeros(len(keys), dtype=np.int64)
    sse = {m: np.zeros(len(keys)) for m in models}
    accurate = {m: np.zeros(len(keys)) for m in models}

    def subset(image, ids):
        return image[:: args.stride, :: args.stride].reshape(-1, *image.shape[2:])[ids]

    for j in sample:
        view = views[j]
        idx = view["original_index"]
        pose = pose_matrix(view["pose"])
        with np.load(args.reference_root / "references" / f"{idx:03d}.npz", allow_pickle=False) as ref:
            if not np.allclose(
                ref["intrinsic"] * np.array([[shape[1]] * 3, [shape[0]] * 3, [1] * 3]), k, rtol=1e-4
            ):
                raise ValueError("Incompatible camera calibration")
            depth = ref["depth"].reshape(shape)
            ids, bins = table.lookup(pixel_rays, depth[:: args.stride, :: args.stride], pose)
            if not len(ids):
                continue
            target = subset(as_rgb(ref["rgb"]), ids)
            z = subset(depth, ids)
        total += np.bincount(bins, minlength=len(keys))
        row = dict(view=idx, pixels=len(ids), target_std=float(target.std(axis=0).mean()))
        for label, model in models.items():
            rgb, d, a = model.render(pose, k, shape)
            error = np.mean(np.square(subset(rgb, ids) - target), axis=1)
            valid = (subset(a, ids) >= 0.5) & (np.abs(subset(d, ids) - z) <= 0.05)
            sse[label] += np.bincount(bins, weights=error, minlength=len(keys))
            accurate[label] += np.bincount(bins, weights=valid, minlength=len(keys))
            row[label] = float(-10 * np.log10(np.mean(error) + 1e-8))
        rows.append(row)
    if not total.sum():
        raise ValueError("No intersections with registered reference depths")

    def scores(i):
        n = int(total[i].sum())
        return (
            {
                m: dict(
                    psnr_db=float(-10 * np.log10(sse[m][i].sum() / n + 1e-8)),
                    depth5_pct=float(100 * accurate[m][i].sum() / n),
                )
                for m in models
            }
            if n
            else {}
        )

    result.update(
        pixels=int(total.sum()),
        views_with_hits=len(rows),
        scores=scores(slice(None)),
        cells=[
            dict(xyz=list(key), visits=keys[key], pixels=int(total[i]), scores=scores(i))
            for i, key in enumerate(keys)
        ],
        per_view=rows,
    )
    (args.output / "quality.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(result["pixels"], result["scores"])


if __name__ == "__main__":
    main()
