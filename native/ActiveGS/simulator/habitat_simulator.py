import habitat_sim
import numpy as np
import quaternion
import torch
import os
import logging
import trimesh
from .utils import SENSOR_TYPE, compute_camera_intrinsic, opencv_to_opengl_camera

# turn off non-critical log from simulator
os.environ["MAGNUM_LOG"] = "quiet"
os.environ["HABITAT_SIM_LOG"] = "quiet"
logger = logging.getLogger("trimesh")
logger.setLevel(logging.ERROR)


class HabitatSimulator:
    def __init__(self, simulator_cfg, scene_cfg):
        print("\n ----------configure habitat simulator----------")

        # get simulator backend config
        backend_cfg = habitat_sim.SimulatorConfiguration()
        backend_cfg.gpu_device_id = 0
        if scene_cfg.get("scene_dataset_config", None):
            backend_cfg.scene_dataset_config_file = str(scene_cfg.scene_dataset_config)
        backend_cfg.scene_id = scene_cfg.scene_id
        backend_cfg.enable_physics = simulator_cfg.physics.enable
        self.scene_name = scene_cfg.scene_name
        self.has_missing_surface = scene_cfg.has_missing_surface
        # Habitat renders RGB-D from the original asset. The geometry reader
        # only needs triangles and bounds, and PIL cannot decode Basis textures.
        kwargs = (
            {"skip_materials": True} if str(scene_cfg.mesh_path).lower().endswith(".basis.glb") else {}
        )
        self.mesh = trimesh.load(scene_cfg.mesh_path, **kwargs)
        self._active_to_habitat = np.eye(4)
        self._active_to_habitat[:3, :3] = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
        bounds = np.array(self.mesh.bounding_box.bounds)
        corners = np.array([[x, y, z] for x in bounds[:, 0] for y in bounds[:, 1] for z in bounds[:, 2]])
        asset_up = scene_cfg.get("asset_up_axis", "y")
        if asset_up == "y":
            corners = corners @ self._active_to_habitat[:3, :3]
        elif asset_up != "z":
            raise ValueError("asset_up_axis must be y or z")
        self.bbox = np.stack([corners.min(0), corners.max(0)])

        # get sensor config
        sensor_specs = []
        self.resolution = np.array(simulator_cfg.sensor.resolution)
        H, W = self.resolution
        self.fov = np.array(simulator_cfg.sensor.fov)
        vfov, hfov = self.fov
        self.intrinsic = compute_camera_intrinsic(
            H, W, vfov, hfov, normalize=simulator_cfg.sensor.normalize
        )
        self.depth_noise_co = simulator_cfg.sensor.depth_noise_co
        self.depth_range = simulator_cfg.sensor.depth_range
        self.legacy_open_interval = simulator_cfg.sensor.get("legacy_open_interval", False)

        # all sensors have the same intrinsic
        for sensor_type in simulator_cfg.sensor.sensor_type:
            sensor_spec = habitat_sim.CameraSensorSpec()
            sensor_spec.uuid = sensor_type
            sensor_spec.sensor_type = SENSOR_TYPE[sensor_type]
            sensor_spec.sensor_subtype = habitat_sim.SensorSubType.PINHOLE
            sensor_spec.resolution = [H, W]
            sensor_spec.vfov = vfov
            sensor_spec.hfov = hfov
            sensor_spec.position = simulator_cfg.sensor.position
            sensor_specs.append(sensor_spec)

        # get agent config
        agent_cfg = habitat_sim.agent.AgentConfiguration()
        agent_cfg.sensor_specifications = sensor_specs

        print(
            "\n scene:",
            self.scene_name,
            "\n bounding_box:",
            self.bbox.tolist(),
            "\n resolution:",
            self.resolution.tolist(),
            "\n fov:",
            self.fov.tolist(),
            "\n depth_range:",
            self.depth_range,
            "\n depth_noise_co:",
            self.depth_noise_co,
        )

        # spawn simulator
        cfg = habitat_sim.Configuration(backend_cfg, [agent_cfg])
        self.sim = habitat_sim.Simulator(cfg)
        if backend_cfg.enable_physics:
            self.sim.set_gravity(simulator_cfg.physics.gravity)

        print("\n ----------load habitat simulator----------")
        self.data = {}

    def simulate(self, c2w, valid_mask_only=False, require_gt=False):
        # simulate agent motion
        c2w_habitat = self._active_to_habitat @ opencv_to_opengl_camera(c2w.numpy())
        orientation = quaternion.from_rotation_matrix(c2w_habitat[:3, :3])
        position = np.array(c2w_habitat[:3, 3])
        agent_state = habitat_sim.agent.AgentState(position, orientation)
        self.sim.get_agent(0).set_state(agent_state)

        # get observations
        obs = self.sim.get_sensor_observations()
        color = obs.get("color", None)
        depth = obs.get("depth", None)
        valid_mask = None

        # use for planning purpose to exclude missing surfaces
        if valid_mask_only and depth is not None:
            valid_mask = depth > 0
            return valid_mask

        # use for mapping and test
        else:
            if color is not None:
                rgb = color[:, :, :3] / 255.0
                rgb = torch.from_numpy(rgb.astype(np.float32))
                rgb = rgb.permute(2, 0, 1)  # (C, H, W)

            if depth is not None:
                valid_mask = depth > 0  # missing surface return depth=0

                if not require_gt:
                    # for mapping
                    near, far = self.depth_range
                    if self.legacy_open_interval:
                        range_mask = (depth > near) & (depth < far)
                    else:
                        # A too-near return must not carve free space to the far plane.
                        valid_mask &= depth >= near
                        range_mask = (depth >= near) & (depth <= far)
                    depth_noise_std = depth * self.depth_noise_co
                    depth_noise = np.random.normal(scale=depth_noise_std)
                    depth += depth_noise
                    depth[~range_mask] = -1.0  # depth = -1 for out of range

                depth[~valid_mask] = -2.0  # missing or below the usable near plane
                depth = torch.from_numpy(depth.astype(np.float32)).unsqueeze(0)  # (1, H, W)

            data_frame = {
                "extrinsic": c2w,
                "intrinsic": self.intrinsic,
                "rgb": rgb,
                "depth": depth,
                "depth_range": torch.tensor(self.depth_range),
            }

            return data_frame
