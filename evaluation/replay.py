"""Make an orbiting cutaway of one or two recorded ROAM-GS runs."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation, Slerp

if __package__:
    from .saved_views import ready_views, select_views
    from .trajectory import read_trace
else:
    from saved_views import ready_views, select_views
    from trajectory import read_trace


def load(path):
    return json.loads(path.read_bytes())


def model_file(run, n):
    return run / "checkpoints" / f"O{n:04d}" / "final_snapshot" / "model.pt"


def get_trace(run, views, cache):
    """Validate cached 3-D waypoints even for a prefix of a longer run."""
    if cache is None:
        return read_trace(run, views)
    rows = load(model_file(run, views).parents[1] / "TIMELINE.json")
    with np.load(cache, allow_pickle=False) as data:
        poses, ends = data["poses"][:views], data["ends"][:views]
        if len(ends) != views:
            raise ValueError("Cached trace is shorter than the requested capture count")
        xyz = data["xyz"][: ends[-1] + 1]
    if ends[0] != 0 or np.any(np.diff(ends) < 0) or ends[-1] + 1 != len(xyz):
        raise ValueError("Invalid waypoint offsets")
    expected = np.asarray([row["world_c2w"] for row in rows])
    np.testing.assert_allclose(poses, expected, rtol=0, atol=1e-5)
    np.testing.assert_allclose(xyz[ends], expected[:, :3, 3], rtol=0, atol=1e-5)
    np.testing.assert_allclose(arclength(xyz)[ends], [r["path_m"] for r in rows], rtol=0, atol=0.001)
    return poses, xyz, ends


def arclength(xyz):
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xyz, axis=0), axis=1))]


class Route:
    """Move along executed edges. Only orientation between captures is synthesized."""

    def __init__(self, poses, xyz, ends):
        self.poses = poses
        self.arc = arclength(xyz)
        self.stops = self.arc[ends]
        keep = np.r_[True, np.diff(self.arc) > 1e-10]
        self.arc, self.xyz = self.arc[keep], xyz[keep]
        if len(poses) > 1:
            self.turn = Slerp(np.arange(len(poses)), Rotation.from_matrix(poses[:, :3, :3]))

    def sample(self, at, trail):
        distance = np.interp(at, np.arange(len(self.stops)), self.stops)
        start = max(0.0, distance - trail)
        mid = self.arc[(self.arc > start) & (self.arc < distance)]
        arc = np.r_[start, mid, distance]
        pts = np.column_stack([np.interp(arc, self.arc, col) for col in self.xyz.T])
        rot = self.turn(at).as_matrix() if len(self.poses) > 1 else self.poses[0, :3, :3]
        return pts, (arc - start) / max(1e-9, distance - start), rot


def basis(azimuth, elevation):
    a, e = np.deg2rad([azimuth, elevation])
    f = np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), -np.sin(e)])
    right = np.array([np.sin(a), -np.cos(a), 0.0])
    return np.stack([right, np.cross(f, right), f], axis=1)


def project(points, camera):
    rot, eye, focal, size = camera
    cam = (points - eye) @ rot
    return cam[:, :2] * (focal / cam[:, 2:3]) + size / 2


def orbit(cloud, tracks, size, azimuth, sweep, elevation):
    """Fit both runs to one slowly varying perspective camera, with room for the frustum."""
    center = (cloud.min(0) + cloud.max(0)) / 2
    distance = max(35.0, 3.7 * float(np.linalg.norm(np.ptp(cloud, axis=0))))
    pad = 0.044 * min(size)
    grid = np.linspace(0.0, 1.0, 61)

    def orientation(t):
        return basis(azimuth + sweep * t, elevation + 3 * np.sin(np.pi * t))

    samples = []
    for t in grid:
        rot = orientation(t)
        eye = center - rot[:, 2] * distance
        focal = distance
        for _ in range(4):
            cam = rot, eye, focal, size
            x = project(cloud, cam)
            path = project(tracks, cam)
            lo = np.minimum(x.min(0), path.min(0))
            hi = np.maximum(x.max(0), path.max(0))
            eye += rot[:, :2] @ ((lo + hi - size) * distance / (2 * focal))
            focal *= np.min((size - 2 * pad) / np.maximum(hi - lo, 0.001))
        samples.append([*((eye - center) @ rot[:, :2]), focal])
    lens = CubicSpline(grid, gaussian_filter1d(samples, 2, axis=0, mode="nearest"))

    def camera(t):
        rot = orientation(t)
        dx, dy, focal = lens(t)
        return rot, center + rot @ [dx, dy, -distance], float(focal), size

    return camera


def state(path, device):
    import torch

    folder = path.parents[1]
    manifest = (folder / "CHECKPOINT.json").read_bytes()
    if (folder / "READY").read_text().strip() != hashlib.sha256(manifest).hexdigest():
        raise ValueError(f"Checkpoint manifest checksum failed at {folder}")
    meta = json.loads(manifest)
    if meta["model_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest():
        raise ValueError(f"Model checksum failed at {path}")
    return torch.load(path, map_location=device, weights_only=True)


class Recording:
    """Load measured maps. Between anchors, spawn surfels from the newly arrived RGB-D only."""

    def __init__(self, run, views, cache):
        self.run = run
        self.identity = load(run / "RUN_IDENTITY.json")
        self.rows = load(model_file(run, views).parents[1] / "TIMELINE.json")
        if [r["accepted"] for r in self.rows] != list(range(1, views + 1)):
            raise ValueError("Expected consecutive capture numbers")
        self.route = Route(*get_trace(run, views, cache))
        self.prefix = 0
        self.anchors = {n for n in ready_views(run) if n <= views}

    def outline(self):
        pts = state(model_file(self.run, len(self.rows)), "cpu")["means"].numpy()
        return pts[:: max(1, len(pts) // 30000)]

    def init_map(self):
        import torch
        from omegaconf import OmegaConf
        from mapping.gaussian_map import GaussianMap

        cfg = load(self.run / "CONFIG.json")["mapper"]["gaussian_map"]
        self.model = GaussianMap(OmegaConf.create(cfg), torch.device("cuda"))

    def add(self, n):
        import torch

        m = self.model
        row = self.rows[n - 1]
        path = self.run / "observations" / f"{n - 1:05d}.npz"
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["observation"]["sha256"]:
            raise ValueError(f"RGB-D checksum failed at {path}")
        with np.load(path, allow_pickle=False) as obs:
            np.testing.assert_allclose(obs["c2w"], row["world_c2w"], atol=1e-5, rtol=0)
            depth = obs["depth"]
            h, w = depth.shape
            k = obs["K"].astype(np.float32)
            k[:2] /= np.array([[w], [h]])
            frame = dict(
                intrinsic=torch.as_tensor(k, device=m.device),
                extrinsic=torch.as_tensor(obs["c2w"], dtype=torch.float32, device=m.device),
                rgb=torch.as_tensor(obs["rgb"], device=m.device)
                .permute(2, 0, 1)
                .float()
                .div_(255)
                .contiguous(),
                depth=torch.as_tensor(depth, dtype=torch.float32, device=m.device)[None],
            )
        m.add_gaussians(frame)
        m.training_data.clear()
        m.training_performance = m.training_performance.new_empty(0)

    def advance(self, count, anchors):
        m = self.model
        for n in range(self.prefix + 1, count + 1):
            if n in anchors:
                saved = state(model_file(self.run, n), m.device)
                for k in ("means", "scales", "rotations", "harmonics", "opacities"):
                    setattr(m, "_" + k, saved[k])
                for k in ("view_scores", "view_supports", "view_means"):
                    setattr(m, k, saved[k])
                if float(m.scale_factor) != float(saved["scale_factor"]):
                    raise ValueError("Incompatible map scale")
            else:
                self.add(n)
            m.is_init = bool(len(m.get_means))
        self.prefix = count


def cutaway(model, camera, cut_z):
    """Rasterize two-sided surfels over white. No changes to the stored map."""
    import torch
    from diff_gaussian_rasterization_2d import GaussianRasterizationSettings, GaussianRasterizer

    rot, eye, focal, (w, h) = camera
    device = model.device

    def tensor(x):
        return torch.as_tensor(x, dtype=torch.float32, device=device).contiguous()

    if not model.is_init:
        return np.full((h, w, 3), 255, dtype=np.uint8)
    mask = model.get_means[:, 2] < cut_z
    xyz = model.get_means[mask].contiguous()
    if not len(xyz):
        return np.full((h, w, 3), 255, dtype=np.uint8)
    view = np.eye(4)
    view[:3, :3], view[:3, 3] = rot.T, -rot.T @ eye
    near, far = 0.05, max(200.0, 2 * np.linalg.norm(eye) + 100.0)
    p = np.zeros((4, 4))
    p[0, 0], p[1, 1] = 2 * focal / w, 2 * focal / h
    p[2, 2], p[2, 3], p[3, 2] = far / (far - near), -far * near / (far - near), 1.0
    settings = GaussianRasterizationSettings(
        image_height=int(h),
        image_width=int(w),
        tanfovx=float(w / (2 * focal)),
        tanfovy=float(h / (2 * focal)),
        bg=tensor([0, 0, 0, 0]),
        scale_modifier=1.0,
        viewmatrix=tensor(view.T),
        projmatrix=tensor((p @ view).T),
        sh_degree=0,
        campos=tensor(eye),
        prefiltered=False,
        render_mask=tensor([]),
        weight_thres=0.03,
        debug=False,
        config=tensor([1, 1, 1, 0, 0]),
    )
    rgb, _, _, alpha, *_ = GaussianRasterizer(raster_settings=settings)(
        means3D=xyz,
        means2D=torch.zeros_like(xyz),
        opacities=model.get_opacities[mask, None].contiguous(),
        confidences=torch.ones(len(xyz), device=device),
        shs=None,
        colors_precomp=model.get_harmonics[mask, 0].contiguous(),
        scales=model.get_scales[mask].contiguous(),
        rotations=model.get_rotations[mask].contiguous(),
        cov3D_precomp=None,
    )
    image = (rgb + 1 - alpha).clamp_(0.0, 1.0)
    return image.mul_(255).round_().byte().permute(1, 2, 0).contiguous().cpu().numpy()


def overlay(image, route, at, cam, trail):
    import cv2

    pts, progress, rotation = route.sample(at, trail)
    width = image.shape[1]
    thickness = max(2, round(0.0034 * width))

    def screen(xyz):
        return np.rint(project(xyz, cam) * 16).astype(np.int32)

    xy = screen(pts)
    for i in range(1, len(xy)):
        if np.array_equal(xy[i - 1], xy[i]):
            continue
        u = (progress[i] + progress[i - 1]) / 2
        color = (round(24 - 15 * u), round(71 + 130 * np.sin(2.15 * u)), round(231 - 178 * u**2))
        cv2.line(image, tuple(xy[i - 1]), tuple(xy[i]), color, thickness, cv2.LINE_AA, shift=4)
    size = cam[3][0] * 0.032 * np.linalg.norm(pts[-1] - cam[1]) / cam[2]
    corners = np.array([[-1, -1, 1.73], [1, -1, 1.73], [1, 1, 1.73], [-1, 1, 1.73]])
    shape = np.vstack([pts[-1], pts[-1] + corners @ rotation.T * (size / 1.73)])
    icon = screen(shape)
    lines = [icon[1:]] + [icon[[0, i]] for i in range(1, 5)]
    for col, stroke in [((255, 255, 255), thickness + 2), ((255, 128, 0), thickness)]:
        cv2.polylines(image, lines[:1], True, col, stroke, cv2.LINE_AA, shift=4)
        cv2.polylines(image, lines[1:], False, col, stroke, cv2.LINE_AA, shift=4)


def caption(image, label, count, total):
    """Put the identifiers in their own margin, below the rotating map."""
    import cv2
    from PIL import Image, ImageDraw, ImageFont
    from matplotlib import get_data_path

    width = image.shape[1]
    band = Image.new("RGB", (width, 2 * int(0.043 * width)), (255, 255, 255))
    d = ImageDraw.Draw(band)
    fonts = Path(get_data_path()) / "fonts/ttf"
    size = int(0.031 * width)
    font = ImageFont.truetype(str(fonts / "DejaVuSans-Bold.ttf"), size)
    val = ImageFont.truetype(str(fonts / "DejaVuSansMono.ttf"), int(0.028 * width))
    x = round(0.047 * width)
    if d.textlength(label, font=font) > width * 0.59:
        raise ValueError("Use a shorter label or --clean")
    d.text((x, size), label, font=font, anchor="lm", fill=(43, 38, 54))
    d.text((width - x, size), f"O{count:03d}  /  {total}", font=val, anchor="rm", fill=(78, 73, 90))
    band = np.asarray(band).copy()
    y = int(0.064 * width)
    for frac, color in [(1, (237, 235, 243)), (count / total, (56, 102, 214))]:
        cv2.line(band, (x, y), (x + round(frac * (width - 2 * x)), y), color, max(2, int(0.003 * width)))
    return np.vstack((image, band))


def capture_frames(views, frames):
    """Map each capture to exactly the same video frame in rendering and metadata."""
    return np.rint(np.linspace(0, frames - 1, views)).astype(np.int64)


def schedule(views, frames, tail):
    # Include every measured observation. A slight deceleration lets the final view settle.
    if frames < views or frames < 2:
        raise ValueError("Allow at least one frame per capture and two frames overall")
    # Put every capture pose on a real output frame, including all checkpoint boundaries.
    keys = capture_frames(views, frames)
    times = np.interp(np.arange(frames + tail), keys, np.arange(views))
    for i, at in enumerate(times):
        phase = i / max(1, frames + tail - 1)
        yield at, phase * (1.2 - 0.2 * phase)


def video_frames(args, records, anchors, labels, cut_z, cloud):
    import cv2

    cv2.setNumThreads(1)
    tracks = np.vstack([r.route.xyz for r in records])
    size = np.array([args.width, 2 * round(args.width * 0.44)])
    orbit_camera = orbit(cloud, tracks, size, args.azimuth, args.sweep, args.elevation)
    frames = round(args.seconds * args.fps)
    tail = round(args.hold * args.fps)
    for frame, (at, t) in enumerate(schedule(args.views, frames, tail)):
        cam = orbit_camera(t)
        count = int(at + 1e-9) + 1
        panels = []
        for r, label in zip(records, labels):
            r.advance(count, anchors)
            img = cutaway(r.model, cam, cut_z)
            overlay(img, r.route, at, cam, args.trail)
            if not args.clean:
                img = caption(img, label, count, args.views)
            panels.append(img)
        if frame % args.fps == 0:
            print(f"Frame {frame + 1}/{frames + tail}   O{count}", flush=True)
        if len(panels) == 2:
            edge = max(1, args.width // 500)
            panels[0][:, -edge:] = [244, 243, 247]
            panels[1][:, :edge] = [244, 243, 247]
        yield np.hstack(panels)


def encode(frames, path, fps):
    exe = shutil.which("ffmpeg")
    if not exe:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
    first = next(frames)
    height, width = first.shape[:2]
    cmd = [
        exe,
        "-v",
        "error",
        "-nostdin",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "4",
        "-preset",
        "fast",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        try:
            proc.stdin.write(first.tobytes())
            for frame in frames:
                proc.stdin.write(frame.tobytes())
        finally:
            proc.stdin.close()
        if proc.wait():
            raise RuntimeError("FFmpeg could not encode the replay")
    return width, height


def growth_seconds(views, fps, seconds):
    if fps < 1 or views < 1:
        raise ValueError("Capture count and frame rate must be positive")
    frames = max(2, views)
    if seconds is None:
        return max(24.0, frames / fps)
    if not math.isfinite(seconds) or round(seconds * fps) < frames:
        raise ValueError("Increase --seconds or --fps to show every capture at least once")
    return seconds


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True, type=Path, help="Primary run, displayed at right in a pair")
    p.add_argument("--compare", type=Path, help="Optional same-scene run to display at left")
    p.add_argument("--trace", type=Path, help="Optional trajectory.py --save-path file for --run")
    p.add_argument("--compare-trace", type=Path, help="Corresponding file for --compare")
    p.add_argument("--labels", nargs="+", help="Panel titles from left to right")
    p.add_argument(
        "--views", type=int, help="End at this saved capture count (default: latest shared checkpoint)"
    )
    p.add_argument("--width", type=int, default=1024, help="Even width of one panel")
    p.add_argument(
        "--seconds", type=float, help="Growth duration (default: 24 s, extended for longer runs)"
    )
    p.add_argument("--hold", type=float, default=3, help="Extra seconds orbiting the final checkpoint")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--azimuth", type=float, default=38, help="Initial viewing direction in degrees")
    p.add_argument("--sweep", type=float, default=58, help="Signed change in azimuth, degrees")
    p.add_argument("--elevation", type=float, default=37)
    p.add_argument("--cut-z", type=float, help="Hide surfels at or above this world height in metres")
    p.add_argument("--trail", type=float, default=6.0, help="Show the most recent N metres")
    p.add_argument("--clean", action="store_true", help="Omit titles and progress counters")
    p.add_argument("--gpu-memory-fraction", type=float, default=1.0)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    try:
        a.views = select_views(a.run, a.views, a.compare)
        a.seconds = growth_seconds(a.views, a.fps, a.seconds)
    except ValueError as error:
        p.error(str(error))
    if not all(math.isfinite(x) for x in (a.azimuth, a.elevation, a.sweep, a.hold, a.trail)):
        p.error("Camera settings, hold time and trail length must be finite")
    if a.hold < 0 or (a.cut_z is not None and not math.isfinite(a.cut_z)):
        p.error("Use a nonnegative hold time and a finite cut height")
    if a.width < 320 or a.width % 2 or a.trail < 0 or not 0 < a.gpu_memory_fraction <= 1:
        p.error("Use an even width >=320, nonnegative trail and a memory fraction in (0,1]")
    dest = a.output
    sidecar = dest.with_suffix(".json")
    if dest.suffix.lower() != ".mp4" or dest.exists() or sidecar.exists():
        p.error("Use a new .mp4 path with space for the matching .json manifest")
    sources = [(a.run, a.trace)]
    if a.compare:
        sources.insert(0, (a.compare, a.compare_trace))
    if a.labels and len(a.labels) != len(sources):
        p.error("Supply one label per panel, from left to right")
    for root, _ in sources:
        if not model_file(root, a.views).is_file():
            p.error(f"Missing O{a.views} model in {root}")
    records = [Recording(root, a.views, cache) for root, cache in sources]
    if len({r.identity["scene"]["scene_name"] for r in records}) != 1:
        p.error("Comparison requires two runs of the same registered scene")
    anchors = set.intersection(*(r.anchors for r in records))
    if a.views not in anchors:
        p.error("Every final checkpoint must be marked READY")
    labels = a.labels or (["Previous run", "Current run"] if a.compare else ["ROAM-GS"])
    cut_z = a.cut_z
    if cut_z is None:
        cut_z = float(records[0].route.poses[0, 2, 3]) + 0.6
    cloud = np.vstack([r.outline() for r in records])
    cloud = cloud[cloud[:, 2] < cut_z]
    if not len(cloud):
        p.error("The cut hides the entire model. Increase --cut-z")
    dest.parent.mkdir(parents=True, exist_ok=True)
    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "native/ActiveGS"))
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(a.gpu_memory_fraction)
    torch.manual_seed(23)
    np.random.seed(23)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp, torch.no_grad():
        for r in records:
            r.init_map()
        path = Path(tmp) / dest.name
        size = encode(video_frames(a, records, anchors, labels, cut_z, cloud), path, a.fps)
        keys = capture_frames(a.views, round(a.seconds * a.fps))
        info = dict(
            scene=records[0].identity["scene"]["scene_name"],
            size=size,
            video_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            panels=[
                dict(
                    label=label,
                    mode=r.identity.get("mode", "reference"),
                    model_hashes={
                        f"O{n:04d}": load(model_file(r.run, n).parents[1] / "CHECKPOINT.json")["model_sha256"]
                        for n in sorted(anchors)
                    },
                    seed=r.identity["seed"],
                    model_sha256=load(model_file(r.run, a.views).parents[1] / "CHECKPOINT.json")[
                        "model_sha256"
                    ],
                )
                for r, label in zip(records, labels)
            ],
            anchors=sorted(anchors),
            between_anchors="Causal Gaussian insertion from recorded RGB-D, no optimizer replay",
            path="Recorded 3-D waypoints with arc-length and camera rotation interpolation",
            anchor_frames={
                f"O{n:04d}": int(keys[n - 1])
                for n in sorted(anchors)
            },
            frames=round(a.seconds * a.fps) + round(a.hold * a.fps),
            fps=a.fps,
            seconds=a.seconds,
            hold=a.hold,
            views=a.views,
            cut_z=cut_z,
            trail_m=a.trail,
            azimuth=a.azimuth,
            elevation=a.elevation,
            sweep=a.sweep,
            clean=a.clean,
        )
        path.replace(dest)
        sidecar.write_text(json.dumps(info, indent=2) + "\n")
    print(f"Wrote {dest} and {sidecar}")


if __name__ == "__main__":
    main()
