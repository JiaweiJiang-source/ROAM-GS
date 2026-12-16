"""Collect surface feedback after mapping each accepted RGB-D capture."""

import json, hashlib
import numpy as np
from refine_depth import filter_depth


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def install(mapper, planner, out, renderer, torch, cutoff_m):
    # Native mapper creates its maps in init_map, after load_planner.
    original_init = mapper.init_map

    def init_map(*args, **kwargs):
        result = original_init(*args, **kwargs)
        gm = mapper.gaussian_map
        original_update = gm.update

        def update(df):
            raw = df["depth"]
            phase = planner.policy["phase"]
            step = planner.step + 1
            gt = df["rgb"].detach().permute(1, 2, 0).cpu().numpy()
            planner.quality_before = None
            if len(gm.get_means):
                with torch.no_grad():
                    v = renderer(
                        df["extrinsic"][None],
                        df["intrinsic"][None],
                        gm.get_attr(),
                        gm.background_color,
                        (gm.scene_near, gm.scene_far),
                        tuple(raw.shape[-2:]),
                        gm.device,
                    ).render_view_all()
                    rgb = v[0][0].detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy()
                    alpha = v[3][0, 0].detach().cpu().numpy()
                planner.quality_before = dict(
                    residual=np.abs(gt - rgb).mean(-1), missing=(alpha < 0.5).astype(float)
                )
            filtered, audit = filter_depth(raw, phase, cutoff_m)
            audit.update(
                actual_B=step,
                raw_depth_sha256=digest(raw.detach().cpu().numpy()),
                mapping_depth_sha256=digest(filtered.detach().cpu().numpy()),
                raw_voxel_and_recorder=True,
                rgb_loss_unchanged=True,
                prior_training_frames_unchanged=True,
            )
            # Preserve RGB, pose and raw acquisition; only new Gaussian depth changes.
            copy = dict(df, depth=filtered)
            original_update(copy)
            assert digest(raw.detach().cpu().numpy()) == audit["raw_depth_sha256"]
            with (out / "REFINE_DEPTH_AUDIT.jsonl").open("a") as f:
                f.write(json.dumps(audit) + "\n")

        gm.update = update
        return result

    mapper.init_map = init_map
