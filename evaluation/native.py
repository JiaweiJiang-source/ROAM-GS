"""Native map rendering and exports for the released ROAM-GS surfel mapper."""

from pathlib import Path
import sys

import numpy as np


def pose_matrix(pose):
    yaw, pitch = np.deg2rad([pose["yaw"], pose.get("pitch", 0.0)])
    forward = [np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), np.sin(pitch)]
    right = [np.sin(yaw), -np.cos(yaw), 0.0]
    c2w = np.eye(4, dtype=np.float32)
    c2w[:3, :3] = np.stack([right, np.cross(forward, right), forward], axis=1)
    c2w[:3, 3] = [pose["x"], pose["y"], pose["z"]]
    return c2w


class Renderer:
    def __init__(self, model):
        import torch

        native = Path(__file__).resolve().parents[1] / "native" / "ActiveGS"
        sys.path.insert(0, str(native))
        from mapping.gaussian_map import GaussianMap
        from utils.operations import GaussianRenderer

        self.renderer = GaussianRenderer
        self.device = torch.device("cuda")
        self.gaussians = GaussianMap(None, self.device)
        # A final .pt stores CPU tensors; native .th files may retain the writer's CUDA index.
        state = torch.load(model, map_location=self.device, weights_only=True)
        fields = {
            "means": "_means",
            "scales": "_scales",
            "harmonics": "_harmonics",
            "opacities": "_opacities",
            "rotations": "_rotations",
            "view_scores": "view_scores",
            "view_supports": "view_supports",
            "view_means": "view_means",
            "near": "scene_near",
            "far": "scene_far",
            "scale_factor": "scale_factor",
        }
        for name, attr in fields.items():
            setattr(self.gaussians, attr, state[name])
        self.gaussians.use_view_distribution = bool(state["use_view_direction"])
        self.gaussians.background_color = torch.as_tensor(
            state["background_color"], device=self.device, dtype=torch.float32
        )
        self.gaussians.is_init = True

    def render(self, c2w, intrinsic, shape):
        import torch

        height, width = shape
        pose = torch.as_tensor(c2w, dtype=torch.float32, device=self.device)
        k = np.asarray(intrinsic) / np.array([[width] * 3, [height] * 3, [1] * 3])
        k = torch.as_tensor(k, dtype=torch.float32, device=self.device)
        gm = self.gaussians
        with torch.no_grad():
            rgb, depth, _, opacity, *_ = self.renderer(
                pose[None],
                k[None],
                gm.get_attr(),
                gm.background_color,
                (gm.scene_near, gm.scene_far),
                shape,
                self.device,
            ).render_view_all()
            return (
                rgb[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy(),
                depth[0, 0].cpu().numpy(),
                opacity[0, 0].cpu().numpy(),
            )


def fuse(args):
    import open3d as o3d

    renderer = Renderer(args.model)
    views = sorted(args.observations.glob("*.npz"))
    if not views:
        raise ValueError("Expected captured observations as numbered .npz files")
    if args.count is not None:
        if args.count < 1 or args.count > len(views):
            raise ValueError("--count must be within the available observation prefix")
        views = views[: args.count]
    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=0.02, sdf_trunc=0.08, color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8
    )
    for frame in views:
        with np.load(frame, allow_pickle=False) as obs:
            pose, k, shape = obs["c2w"], obs["K"], obs["rgb"].shape[:2]
        height, width = shape
        rgb, depth, alpha = renderer.render(pose, k, shape)
        valid = np.isfinite(depth) & (depth > 0) & (alpha >= 0.5)
        if not valid.any():
            continue
        depth = np.ascontiguousarray(np.where(valid, depth, 0), dtype=np.float32)
        rgb8 = np.ascontiguousarray(np.rint(rgb * 255), dtype=np.uint8)
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(rgb8),
            o3d.geometry.Image(depth),
            depth_scale=1.0,
            depth_trunc=float(depth.max()) + 1.0,
            convert_rgb_to_intensity=False,
        )
        intr = o3d.camera.PinholeCameraIntrinsic(
            width, height, k[0, 0], k[1, 1], k[0, 2] - 0.5, k[1, 2] - 0.5
        )
        volume.integrate(rgbd, intr, np.linalg.inv(pose).astype(np.float64))
    mesh = volume.extract_triangle_mesh()
    if not len(mesh.triangles):
        raise ValueError("No triangles after TSDF fusion; check supported depth and camera poses")
    mesh.compute_vertex_normals()
    if not o3d.io.write_triangle_mesh(str(args.output), mesh):
        raise OSError(f"Could not write {args.output}")


def write_splats(model, output):
    import torch

    state = torch.load(model, map_location="cpu", weights_only=True)

    def array(key):
        return state[key].detach().float().numpy()

    xyz = array("means")
    appearance = array("harmonics")
    if appearance.shape != (len(xyz), 1, 3):
        raise ValueError("Expected one RGB coefficient per native surfel")
    rotations = array("rotations")
    lengths = np.linalg.norm(rotations, axis=1, keepdims=True)
    if np.any(lengths == 0):
        raise ValueError("Invalid zero-length surfel quaternion")
    scales = np.exp(array("scales").astype(np.float64)) * float(state["scale_factor"])
    scales = np.log(np.clip(scales, 1e-12, 0.05))
    fields = [
        "x",
        "y",
        "z",
        "nx",
        "ny",
        "nz",
        "f_dc_0",
        "f_dc_1",
        "f_dc_2",
        "opacity",
        "scale_0",
        "scale_1",
        "scale_2",
        "rot_0",
        "rot_1",
        "rot_2",
        "rot_3",
    ]
    columns = np.column_stack(
        [
            xyz,
            np.zeros_like(xyz),
            (appearance[:, 0] - 0.5) / 0.28209479177387814,
            array("opacities"),
            scales,
            rotations / lengths,
        ]
    )
    if columns.shape[1] != len(fields) or not np.isfinite(columns).all():
        raise ValueError("Invalid Gaussian parameters in source checkpoint")
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(xyz)}"]
    header += [f"property float {name}" for name in fields] + ["end_header"]
    with output.open("xb") as f:
        f.write(("\n".join(header) + "\n").encode("ascii"))
        columns.astype("<f4").tofile(f)
