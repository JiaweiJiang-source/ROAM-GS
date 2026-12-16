"""ROAM-GS camera planning in observed 3D free space.

The planner requests RGB-D only at selected endpoints. Capture pitch is
restricted to 0 or ±60 degrees. The internal R1_UAV identifier selects the
3D adaptation of the R1 scoring rules. Active-GS utilities use the same
candidate pool.
"""

import itertools, json, math, time, os, hashlib
from pathlib import Path
import numpy as np
from frontier_policy import schedule, score as phase_score, reachable_frontiers
import region_frontier as rf
import region_lock as rl
import goal_value as gv
import surface_goal as sg
import refine_controller as rc

PITCHES = (-60.0, 0.0, 60.0)
RES = 0.20


def pose_matrix(xyz, yaw, pitch):
    y, p = np.deg2rad([yaw, pitch])
    f = np.array([np.cos(p) * np.cos(y), np.cos(p) * np.sin(y), np.sin(p)])
    r = np.array([np.sin(y), -np.cos(y), 0.0])
    m = np.eye(4, dtype=np.float32)
    m[:3, :3] = np.stack([r, np.cross(f, r), f], axis=1)
    m[:3, 3] = xyz
    return m


def angles(m):
    f = m[:3, 2]
    return np.degrees([np.arctan2(f[1], f[0]), np.arcsin(np.clip(f[2], -1, 1))])


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def segment_cells(a, b, bbox, size):
    """3-D supercover, including all touching cells on simultaneous crossings."""
    a = (np.asarray(a) - bbox) / size
    b = (np.asarray(b) - bbox) / size
    delta = b - a
    cuts = [0.0, 1.0]
    for k in range(3):
        if abs(delta[k]) < 1e-10:
            continue
        lo, hi = sorted([a[k], b[k]])
        cuts.extend(
            (j - a[k]) / delta[k]
            for j in range(math.floor(lo) + 1, math.ceil(hi))
            if 0 < (j - a[k]) / delta[k] < 1
        )
    cuts = sorted(set(cuts))
    points = [a + delta * t for t in cuts] + [a + delta * ((x + y) / 2) for x, y in zip(cuts, cuts[1:])]
    cells = set()
    for p in points:
        choices = [
            ([int(round(v)) - 1, int(round(v))] if abs(v - round(v)) < 1e-7 else [int(np.floor(v))])
            for v in p
        ]
        cells.update(itertools.product(*choices))
    return cells


def linear_motion(start, end, waypoints, step=0.20):
    """Follow checked graph polyline, never use an unchecked Bezier shortcut."""
    xyz = [np.asarray(start[:3, 3])]
    for q in waypoints:
        q = np.asarray(q)
        old = xyz[-1]
        n = max(1, int(np.ceil(np.linalg.norm(q - old) / step)))
        if np.linalg.norm(q - old) > 1e-7:
            xyz.extend(old + (q - old) * (i / n) for i in range(1, n + 1))
    y0, p0 = angles(start)
    y1, p1 = angles(end)
    n = max(len(xyz) - 1, int(np.ceil(max(abs(wrap(y1 - y0)), abs(p1 - p0)) / 30)), 1)
    # Position progression retains each graph waypoint (no shortcut).
    while len(xyz) < n + 1:
        xyz.append(xyz[-1].copy())
    out = [
        pose_matrix(q, y0 + wrap(y1 - y0) * (i / n), p0 + (p1 - p0) * (i / n))
        for i, q in enumerate(xyz[1:], 1)
    ]
    out[-1] = end.copy()
    return np.stack(out)


def interior_prefix(full, n, origin, size):
    """Stop at an interior waypoint if an interpolated prefix ends on a grid face.

    An observation can change the neighbouring safety mask. Avoid a grid-face
    stop that could then invalidate even a zero-length rotation on the next step.
    The route stays a prefix of the original, independently checked polyline.
    """
    while 1 < n < len(full):
        cell = (full[n - 1, :3, 3] - origin) / size
        if np.all(np.abs(cell - np.rint(cell)) > 1e-5):
            break
        n -= 1
    return n


def score_terms(end, union, progress, length, rotation, revisit):
    # Combine endpoint and route evidence. Rotation cost accounts for yaw and pitch.
    return float(
        end[0]
        + 0.30 * union[0]
        + 0.5 * end[1]
        + 0.15 * union[1]
        + 0.65 * end[2]
        + 0.20 * union[2]
        + 0.65 * end[3]
        + 0.20 * union[3]
        + 0.50 * np.clip(progress, -1, 1)
        - 0.10 * length
        - 0.06 * rotation / 90.0
        - 0.25 * revisit
    )


def make_planner(cfg, device, arm, out):
    import torch
    from planning.confidence import Confidence
    from utils.operations import sample_image_grid, get_world_rays
    from einops import rearrange

    class UAV(Confidence):
        compact = False
        routes = None
        explore = False
        prefer_local = False
        inspect_patches = False
        room_check = None
        check_return = False
        frontier_weights = None

        def __init__(self):
            super().__init__(cfg, device)
            self.arm = arm
            self.out = Path(out)
            self.step = 0
            self.surface = {}
            self.history = []
            self.missing_returns = None
            self.goal = None
            self.goal_age = 0
            self.receipts = []
            self.phase_state = {}
            self.policy = schedule("explore")
            self.region_state = rf.initialize()
            self.region_goal = None
            self.mission = rl.initialize()
            self.quality_state = sg.initialize()
            self.quality_before = None
            self.quality_outcome = None

        @torch.no_grad()
        def observed(self, df, pred, opacity):
            """Only called on the actual accepted RGB-D; predicted candidate RGB is absent."""
            m = df["extrinsic"].detach().cpu().numpy()
            self.history.append(m.copy())
            self.step += 1
            if self.arm != "R1_UAV":
                return
            h, w = df["depth"].shape[-2:]
            xy, _ = sample_image_grid((h, w), device=self.device)
            xy = rearrange(xy, "h w xy -> (h w) () xy")
            org, direction = get_world_rays(xy, df["extrinsic"], df["intrinsic"])
            d = df["depth"].reshape(-1)
            points = (org + direction * d[:, None, None]).reshape(-1, 3).cpu().numpy()
            depth = d.cpu().numpy()
            if self.explore:
                self.no_depth = depth.reshape(h, w) == -2
            gt = df["rgb"].detach().permute(1, 2, 0).cpu().numpy()
            err = np.abs(gt - pred).mean(-1).reshape(-1)
            miss = (np.asarray(opacity).reshape(-1) < 0.5).astype(float)
            # Sample a fixed pixel grid from the current observation.
            ids = np.arange(0, len(points), 16)
            ids = ids[np.isfinite(points[ids]).all(1) & np.isfinite(depth[ids]) & (depth[ids] > 0)]
            seen = set()
            for i in ids:
                k = tuple(np.floor(points[i] / RES).astype(int))
                if k in seen:
                    continue
                seen.add(k)
                r = self.surface.setdefault(
                    k, dict(nav=0, gs=0, residual=0.0, missing=0.0, dirs=[], last_seen=0)
                )
                v = m[:3, 3] - (np.array(k) + 0.5) * RES
                v = v / max(np.linalg.norm(v), 1e-8)
                if (
                    not r["dirs"]
                    or min(np.degrees(np.arccos(np.clip(np.dot(v, d), -1, 1))) for d in r["dirs"]) > 30
                ):
                    r["dirs"].append(v.tolist())
                r.update(
                    nav=r["nav"] + 1,
                    gs=r["gs"] + 1,
                    residual=0.5 * r["residual"] + 0.5 * float(err[i]),
                    missing=0.5 * r["missing"] + 0.5 * float(miss[i]),
                    last_seen=self.step,
                )
            previous = self.quality_before
            valid = np.isfinite(points).all(1) & np.isfinite(depth) & (depth > 0)
            before_err = None if previous is None else previous["residual"].reshape(-1)[valid]
            before_miss = None if previous is None else previous["missing"].reshape(-1)[valid]
            self.quality_outcome = sg.observe_outcome(
                self.quality_state,
                self.step,
                m,
                points[valid],
                before_err,
                err[valid],
                before_miss,
                miss[valid],
            )
            self.quality_before = None

        def geometry(self, vm):
            self.bb = vm.bbox[0].cpu().numpy()
            self.sz = vm.size.cpu().numpy()
            self.dim = vm.dim.cpu().numpy()
            self.free = vm.free_mask.cpu().numpy().reshape(tuple(self.dim))
            self.safe = vm.free_mask_w_margin.cpu().numpy().reshape(tuple(self.dim))
            self.front = vm.voxel_centers[vm.frontier_mask].cpu().numpy()
            # Start cell is the actual occupied camera location, not an invented free sphere.
            self.startcell = tuple(np.floor((self.pose[:3, 3].numpy() - self.bb) / self.sz).astype(int))
            mask = self.safe.copy()
            if all(0 <= self.startcell[i] < self.dim[i] for i in range(3)):
                mask[self.startcell] = True
            self.traversable = mask
            if not self.compact:
                vm.graph.update_graph(mask.reshape(-1))

        def safe_segment(self, a, b):
            for c in segment_cells(a, b, self.bb, self.sz):
                if any(c[i] < 0 or c[i] >= self.dim[i] for i in range(3)) or not self.traversable[c]:
                    return False
            return True

        def feasible(self, path):
            pts = np.concatenate([self.pose[None, :3, 3].numpy(), path[:, :3, 3]])
            return all(self.safe_segment(a, b) for a, b in zip(pts, pts[1:]))

        def visible(self, m, points):
            if not len(points):
                return np.zeros(0, bool), np.zeros(0)
            rel = points - m[:3, 3]
            cam = rel @ m[:3, :3]
            dist = np.linalg.norm(rel, axis=1)
            k = self.K
            z = cam[:, 2]
            u = k[0, 0] * cam[:, 0] / np.maximum(z, 1e-8) + k[0, 2]
            v = k[1, 1] * cam[:, 1] / np.maximum(z, 1e-8) + k[1, 2]
            good = (z > 0.20) & (dist <= 4) & (u >= 0) & (u <= 1) & (v >= 0) & (v <= 1)
            ids = np.flatnonzero(good)
            if len(ids):
                # Ray sample spacing at most half the smallest voxel dimension. Endpoint
                # surface cells may be occupied; all prior ray cells must be observed free.
                n = int(np.ceil(4 / (min(self.sz) * 0.5))) + 1
                t = np.linspace(0, 1, n, endpoint=False)[1:]
                target = np.floor((points[ids] - self.bb) / self.sz).astype(int)
                if self.compact:
                    from fast_planner import clear_rays

                    good[ids] = clear_rays(
                        m[:3, 3], rel[ids], target, t, self.bb, self.sz, self.startcell, self.free
                    )
                else:
                    q = m[:3, 3] + rel[ids, None, :] * t[None, :, None]
                    ix = np.floor((q - self.bb) / self.sz).astype(int)
                    inside = ((ix >= 0) & (ix < self.dim)).all(2)
                    ixclip = np.minimum(np.maximum(ix, 0), self.dim - 1)
                    known = self.free[ixclip[:, :, 0], ixclip[:, :, 1], ixclip[:, :, 2]]
                    last = (ix == target[:, None, :]).all(2)
                    origin = (ix == np.array(self.startcell)).all(2)
                    good[ids] = ((known | last | origin) & inside).all(1)
            return good, np.minimum(1.0, 1.6 / np.maximum(0.5, dist))

        def terms(self, m):
            visible, discount = self.visible(m, self.pts)
            weight = discount * visible * (0.5 + 0.5 * np.exp(-(self.step - self.ages) / 60))
            complement = np.zeros(len(self.rows))
            for i in np.flatnonzero(visible):
                dirs = self.rows[i]["dirs"]
                if dirs:
                    v = m[:3, 3] - self.pts[i]
                    v /= max(np.linalg.norm(v), 1e-8)
                    sep = min(np.degrees(np.arccos(np.clip(np.dot(v, d), -1, 1))) for d in dirs)
                    need = max(self.missing[i], self.residual[i], 0.35 if len(dirs) < 2 else 0.0)
                    complement[i] = np.clip((sep - 30) / 60, 0, 1) * need
            fv, _ = self.visible(m, self.front_sample)
            return (
                np.stack(
                    [
                        weight * self.first,
                        weight * complement,
                        weight * (0.6 * self.missing + 0.4 * self.residual),
                    ],
                    1,
                ),
                fv,
            )

        def prepare_terms(self):
            items = sorted(self.surface.items())
            if self.room_check is not None:
                self.room_check.prepare(items, RES, self.history[-1][:3, 3], self.step)
            ids = np.linspace(0, len(items) - 1, min(len(items), 1024), dtype=int) if items else []
            selected = [items[i] for i in ids]
            self.pts = np.array([(np.array(k) + 0.5) * RES for k, r in selected]).reshape(-1, 3)
            self.rows = [r for k, r in selected]
            self.ages = np.array([r["last_seen"] for r in self.rows])
            self.first = np.array([r["gs"] == 0 for r in self.rows], float)
            self.missing = np.array([r["missing"] for r in self.rows])
            self.residual = np.minimum(1, np.array([r["residual"] for r in self.rows]) / 0.15)
            ids = (
                np.linspace(0, len(self.front) - 1, min(len(self.front), 1024), dtype=int)
                if len(self.front)
                else []
            )
            self.front_sample = self.front[ids] if len(ids) else np.empty((0, 3))

        def aggregate(self, surface, frontier):
            count = (
                frontier.sum()
                if self.frontier_weights is None
                else self.frontier_weights[frontier].sum()
            )
            return np.r_[
                np.minimum(1, surface.sum(0) * RES**2 / 2),
                min(1, float(count) * float(np.mean(self.sz)) ** 2 / 2),
            ]

        @torch.no_grad()
        def plan(self, maps, simulator, recorder):
            gm, vm = maps
            t0 = time.time()
            self.geometry(vm)
            self.reachable_front, self.connected = reachable_frontiers(
                self.traversable, self.startcell, self.front, self.bb, self.sz
            )

            # Phase scoring changes do not cancel an active region mission.
            unknown = vm.unknown_mask.cpu().numpy().reshape(tuple(self.dim))
            region_outcome = rf.observe_outcome(
                self.region_state, self.step, int(self.free.sum()), unknown
            )
            old_members = list(
                self.region_state["regions"].get(str(self.mission["region_id"]), {}).get("members", [])
            )
            regions = rf.clusters(
                self.region_state, self.reachable_front, self.bb, self.sz, self.dim, self.step
            )
            frontier_regions = regions
            self.K = simulator.intrinsic.cpu().numpy()
            self.prepare_terms()
            opportunity_map = None
            if self.explore:
                from exploration import Exploration, MissingReturns

                unseen = vm.unexplored_mask.cpu().numpy().reshape(tuple(self.dim))
                if self.missing_returns is None:
                    self.missing_returns = MissingReturns(unseen.shape)
                self.missing_returns.update(
                    vm.voxel_centers.cpu().numpy(), self.history[-1], self.K, self.no_depth, unseen
                )
                self.frontier_weights = self.missing_returns.weights(
                    self.front_sample, self.bb, self.sz, unseen
                )
                opportunity_map = Exploration(
                    self.bb,
                    self.sz,
                    self.K,
                    ~(self.free | unseen),
                    unseen & unknown,
                    self.missing_returns.attempts,
                )
            quality_regions = sg.regions(self.quality_state, self.pts, self.rows, self.step)
            for r in quality_regions:
                self.region_state["regions"][str(r["id"])] = r["memory"]
            regions = frontier_regions + quality_regions

            def phase_path_check(m):
                wps, ln = self.path_planner.search_goal(self.pose[:3, 3].numpy(), m[None, :3, 3], vm)
                if not np.isfinite(ln[0]):
                    return None
                xyz = vm.index_2_xyz(wps[0]).cpu().numpy()
                xyz = np.concatenate([xyz, m[None, :3, 3]])
                full = linear_motion(self.pose.numpy(), m, xyz)
                return rl.route_length(self.pose.numpy(), full) if self.feasible(full) else None

            safe_connected = (
                vm.voxel_centers[
                    torch.as_tensor((self.safe & self.connected).reshape(-1), device=self.device)
                ]
                .cpu()
                .numpy()
            )

            def survey():
                return rc.survey(
                    frontier_regions,
                    safe_connected,
                    self.pose[:3, 3].numpy(),
                    self.visible,
                    pose_matrix,
                    PITCHES,
                    phase_path_check,
                    self.sz,
                )

            opportunity = survey if self.compact else survey()
            travel = dict(valid_goal=False, progress_m=0.0, remaining_m=None)
            if self.goal is not None and self.region_goal is not None:
                current = phase_path_check(self.goal)
                previous = self.phase_state.get("travel_goal")
                matched = previous is not None and np.allclose(previous["goal"], self.goal, atol=1e-6)
                travel = dict(
                    valid_goal=current is not None and self.region_goal.get("visible_count", 0) > 0,
                    progress_m=(
                        float(previous["remaining"] - current)
                        if matched and current is not None
                        else 0.0
                    ),
                    remaining_m=current,
                )
            phase, self.phase_evidence = rc.advance(
                self.phase_state,
                self.step,
                int(self.free.sum()),
                int(unknown.sum()),
                opportunity,
                travel,
                os.environ.get("R1_UAV_QUALIFICATION_PHASE", "off") == "explore_then_refine",
            )
            self.policy = schedule(phase)
            if self.quality_outcome and self.quality_outcome.get("observation_attempt"):
                self.mission["mode"] = "observe"
                if self.quality_outcome.get("release_reason"):
                    rl.release(self.mission, self.step, self.quality_outcome["release_reason"])

            rl.remap(self.mission, old_members, regions, self.step)
            by_region = {r["id"]: r for r in regions}
            relocating = rf.relocating(self.region_state, self.phase_evidence)
            if (
                region_outcome
                and region_outcome.get("observation_attempt")
                and self.mission["region_id"] is not None
            ):
                self.mission["mode"] = "observe"
                if (
                    region_outcome["new_free_cells"] > 2
                    or region_outcome["target_unknown_revealed"] > 2
                ):
                    rl.release(self.mission, self.step, "actual_arrival_observation_gained_information")
            self.region_state["locked_region_id"] = self.mission["region_id"]
            if region_outcome and region_outcome.get("release_reason"):
                rl.release(self.mission, self.step, region_outcome["release_reason"])
            if self.mission["region_id"] is None:
                self.goal = None
                self.goal_age = 0
                self.region_goal = None
            self.region_state["locked_region_id"] = self.mission["region_id"]

            self.K = simulator.intrinsic.cpu().numpy()
            # Sample candidate positions from the current voxel map and
            # evaluate camera orientations at the configured capture pitches.
            inspection = None
            if self.room_check is not None:
                from room import RoomInspection

                inspection = RoomInspection(self.history)
            elif self.inspect_patches:
                from repair import Inspection

                inspection = Inspection(self.history)
            vm.update_utility(gm, self.use_confidence)
            roi = self.generate_roi_candidates(vm, min(30, self.max_roi_sample_num))
            parts = []
            metadata = []
            if len(roi):
                parts.extend(x.numpy() for x in roi[:30])
                metadata.extend([None] * len(parts))
            valid = (
                vm.voxel_centers[torch.as_tensor(self.safe.reshape(-1), device=self.device)]
                .cpu()
                .numpy()
            )
            local = valid[
                np.linalg.norm(valid - self.pose[:3, 3].numpy(), axis=1)
                <= (self.policy["local_radius_m"] if self.arm == "R1_UAV" else self.radius)
            ]
            if self.arm == "R1_UAV":
                proposals, region_records = rf.proposals(
                    self.region_state,
                    frontier_regions,
                    vm.voxel_centers[
                        torch.as_tensor((self.safe & self.connected).reshape(-1), device=self.device)
                    ]
                    .cpu()
                    .numpy(),
                    self.pose[:3, 3].numpy(),
                    self.policy,
                    self.step,
                    self.visible,
                    pose_matrix,
                    PITCHES,
                    relocating or self.explore,
                    view_opportunity=opportunity_map,
                )
                parts.extend(x["pose"] for x in proposals)
                metadata.extend(proposals)

                def quality_view_value(m, indices):
                    t, _ = self.terms(m)
                    v = t[np.asarray(indices, dtype=int)][:, [2, 1]]
                    return float(np.minimum(1.0, v.sum(0) * RES**2 / 2.0) @ sg.weights(phase)[1:])

                # Ablation modules keep their original proposal signatures.
                proposal_options = (
                    {"prefer_local": True}
                    if self.prefer_local and (phase == "refine" or inspection is not None)
                    else {}
                )
                if inspection is not None:
                    proposal_options["inspection"] = inspection
                quality_proposals, quality_records = sg.proposals(
                    quality_regions,
                    safe_connected,
                    self.pose[:3, 3].numpy(),
                    self.step,
                    self.visible,
                    pose_matrix,
                    PITCHES,
                    quality_view_value,
                    self.mission["region_id"],
                    **proposal_options,
                )
                parts.extend(x["pose"] for x in quality_proposals)
                metadata.extend(quality_proposals)
                region_records.extend(quality_records)

            pool = local if len(local) else np.empty((0, 3))
            if opportunity_map is not None:
                turns = opportunity_map.look_around(self.pose[:3, 3].numpy(), pose_matrix, PITCHES)
                turns = turns[: max(0, 100 - len(parts))]
                parts.extend(turns)
                metadata.extend([None] * len(turns))
            for _ in range(100 - len(parts)):
                xyz = pool[np.random.randint(len(pool))] if len(pool) else self.pose[:3, 3].numpy()
                parts.append(
                    pose_matrix(xyz, float(np.random.uniform(0, 360)), float(np.random.choice(PITCHES)))
                )
                metadata.append(None)
            for m in parts:
                y, p = angles(m)
                m[:3, :3] = pose_matrix(m[:3, 3], y, min(PITCHES, key=lambda x: abs(x - p)))[:3, :3]
            if self.goal is not None and self.mission["region_id"] is not None:
                rg = by_region.get(self.mission["region_id"])
                meta = self.region_goal
                if rg is not None and meta:
                    pts = rg["points"][
                        np.linspace(0, len(rg["points"]) - 1, min(64, len(rg["points"])), dtype=int)
                    ]
                    meta = dict(
                        meta,
                        region_id=rg["id"],
                        region_points=pts,
                        visible_count=int(self.visible(self.goal, pts)[0].sum()),
                    )
                    if rf.progress_gate(meta, self.step, self.region_state) > 0:
                        parts.insert(0, self.goal.copy())
                        metadata.insert(0, meta)
                        parts = parts[:100]
                        metadata = metadata[:100]
                    else:
                        self.goal = None
                        self.region_goal = None
                        # Keep region mission and try another valid observation point in it.
            mission_before = json.loads(json.dumps(self.mission))
            route_feedback = None

            unknown_ids, unknown_population = gv.sample_unknown(
                vm.frontier_mask.cpu().numpy().reshape(tuple(self.dim)), unknown
            )
            unknown_points = (
                vm.voxel_centers[torch.as_tensor(unknown_ids, device=self.device)].cpu().numpy()
            )
            unknown_probability = vm.voxel_states.cpu().numpy().reshape(-1)[unknown_ids]
            entropy_weights = gv.entropy(unknown_probability)
            unknown_visibility_cache = {}

            def unknown_visible(pose):
                key = np.asarray(pose, dtype=np.float32).tobytes()
                if key not in unknown_visibility_cache:
                    unknown_visibility_cache[key] = self.visible(pose, unknown_points)[0]
                return unknown_visibility_cache[key]

            goal_evaluations = []
            mats = np.stack(parts).astype(np.float32)
            wps, lens = self.path_planner.search_goal(self.pose[:3, 3].numpy(), mats[:, :3, 3], vm)
            candidates = []
            seen = set()
            for m, wp, ln, meta in zip(mats, wps, lens, metadata):
                rec = next((r for r in region_records if meta and r["id"] == meta["region_id"]), None)
                if not np.isfinite(ln):
                    if rec is not None:
                        rec["path_rejections"] += 1
                    continue
                xyz = vm.index_2_xyz(wp).cpu().numpy()
                xyz = np.concatenate([xyz, m[None, :3, 3]])
                full = linear_motion(self.pose.numpy(), m, xyz)
                full_route = rl.route_length(self.pose.numpy(), full)
                goal_safe = bool(self.feasible(full))
                if not goal_safe:
                    continue
                memory = self.region_state["regions"].get(str(meta["region_id"]), {}) if meta else {}
                novelty = (
                    max(gv.CONFIG["novelty_floor"], 1 / (1 + memory.get("no_gain_streak", 0)))
                    if meta
                    else 1.0
                )
                goal_info = gv.goal_record(
                    unknown_visible(m) if goal_safe else np.zeros(len(unknown_ids), bool),
                    novelty,
                    goal_safe,
                    full_route,
                    entropy_weights,
                )
                qt, _ = self.terms(m)
                quality_novelty = 1 / (1 + memory.get("no_gain_streak", 0)) ** 2
                quality_info = sg.goal_record(
                    goal_info,
                    qt,
                    sg.directions(m, self.pts),
                    quality_novelty,
                    phase,
                    RES,
                    full_route,
                    goal_safe,
                )
                goal_info["unknown_rank_prior"] = goal_info["rank_prior"]
                goal_info["rank_prior"] = quality_info["rank_prior"]
                if opportunity_map is not None:
                    goal_info["rank_prior"] += opportunity_map(m) * novelty / (1 + full_route / 6.0)
                goal_info["index"] = None if self.compact else len(goal_evaluations)
                if not self.compact:
                    goal_evaluations.append(
                        dict(
                            index=goal_info["index"],
                            pose=m.tolist(),
                            region_id=meta["region_id"] if meta else None,
                            full_path_safe=goal_safe,
                            full_route_m=full_route,
                            visible_unknown_indices=np.flatnonzero(goal_info["mask"]).tolist(),
                            novelty=novelty,
                            no_gain_streak=memory.get("no_gain_streak", 0),
                            entropy_bits=goal_info["entropy_bits"],
                            value=goal_info["value"],
                            rank_prior=goal_info["rank_prior"],
                            quality_value=quality_info["value"],
                            quality_terms=quality_info["terms"].tolist(),
                            quality_directions=quality_info["directions"].tolist(),
                            quality_novelty=quality_novelty,
                            region_kind=None if meta is None else meta.get("region_kind", "frontier"),
                        )
                    )
                is_locked = (
                    self.goal is not None
                    and np.linalg.norm(m - self.goal) < 1e-5
                    and self.mission["region_id"] is not None
                )
                if is_locked:
                    route_feedback = rl.feedback(self.mission, self.step, m, full_route)
                horizons = (
                    rl.CONFIG["travel_prefixes"]
                    if meta is not None and not rl.arrived(self.pose.numpy(), m)
                    else rl.CONFIG["observe_prefixes"]
                )
                for n in sorted(set(min(h, len(full)) for h in horizons)):
                    if self.compact:
                        n = interior_prefix(full, n, self.bb, self.sz)
                    path = full[:n].copy()
                    y, p = angles(path[-1])
                    path[-1] = pose_matrix(path[-1, :3, 3], y, min(PITCHES, key=lambda x: abs(x - p)))
                    sig = tuple(np.round(path[-1].reshape(-1), 4))
                    if sig in seen:
                        continue
                    if not self.feasible(path):
                        if rec is not None:
                            rec["path_rejections"] += 1
                        continue
                    if rec is not None:
                        rec["valid_paths"] += 1
                        rec["status"] = "safe_path_and_visible_destination"
                    seen.add(sig)
                    candidates.append(
                        dict(
                            path=path,
                            **({"checked_route": full} if self.check_return else {}),
                            goal=m.copy(),
                            region_meta=meta,
                            full_route_m=full_route,
                            remaining_route_m=rl.suffix_length(full, n),
                            prefix_route_m=full_route - rl.suffix_length(full, n),
                            goal_info=goal_info,
                            quality_info=quality_info,
                        )
                    )
            # Bounded yaw/pitch fallback stays at the actual measured position.
            if not candidates:
                y, _ = angles(self.pose.numpy())
                for dy in (30, -30, 90, 180):
                    for pitch in PITCHES:
                        m = pose_matrix(self.pose[:3, 3].numpy(), y + dy, pitch)
                        path = linear_motion(self.pose.numpy(), m, [m[:3, 3]])
                        if self.feasible(path):
                            candidates.append(
                                dict(
                                    path=path,
                                    goal=m,
                                    region_meta=None,
                                    full_route_m=0.0,
                                    remaining_route_m=0.0,
                                    prefix_route_m=0.0,
                                    goal_info=dict(
                                        gv.goal_record(
                                            np.zeros(len(unknown_ids), bool),
                                            0.0,
                                            False,
                                            0.0,
                                            entropy_weights,
                                        ),
                                        index=None,
                                    ),
                                )
                            )
            if not candidates:
                raise RuntimeError("No checked 3-D path or in-place camera motion; preserve failure")
            for c in candidates:
                if "quality_info" not in c:
                    c["quality_info"] = sg.goal_record(
                        c["goal_info"],
                        np.zeros((len(self.pts), 3)),
                        sg.directions(c["goal"], self.pts),
                        0.0,
                        phase,
                        RES,
                        0.0,
                        False,
                    )
            # Same bounded candidate evaluation count for both policies.
            # Goal priority is evaluated before candidate thinning and before mission lock.
            # keep_candidates reserves the active goal before thinning the pool.
            candidates = sorted(candidates, key=lambda c: -c["goal_info"]["rank_prior"])
            candidates = rl.keep_candidates(
                candidates, 100, self.goal if self.mission["region_id"] is not None else None
            )
            if (
                mission_before["region_id"] is not None
                and self.mission["region_id"] is None
                and self.mission.get("release_reason")
                in [
                    "distance_scaled_travel_budget_exhausted",
                    "remaining_route_not_decreasing_over_five_observations",
                ]
            ):
                rid = mission_before["region_id"]
                self.region_state["regions"][str(rid)]["cooldown_until"] = self.step + 20
                others = [
                    c
                    for c in candidates
                    if not c.get("region_meta") or c["region_meta"]["region_id"] != rid
                ]
                if others:
                    candidates = others
                else:
                    for c in candidates:
                        c["region_meta"] = None
                        c["goal_info"] = dict(
                            gv.goal_record(
                                np.zeros(len(unknown_ids), bool), 0.0, False, 0.0, entropy_weights
                            ),
                            index=None,
                        )
                        c["quality_info"] = sg.goal_record(
                            c["goal_info"],
                            np.zeros((len(self.pts), 3)),
                            sg.directions(c["goal"], self.pts),
                            0.0,
                            phase,
                            RES,
                            0.0,
                            False,
                        )
            if inspection is not None:
                candidates = inspection.admissible(candidates)
            paths = [c["path"] for c in candidates]
            ends = np.stack([p[-1] for p in paths])
            lengths = []
            rotations = []
            for p in paths:
                pp = np.concatenate([self.pose.numpy()[None], p])
                lengths.append(float(np.linalg.norm(np.diff(pp[:, :3, 3], axis=0), axis=1).sum()))
                aa = np.array([angles(x) for x in pp])
                rotations.append(float(np.abs(wrap(np.diff(aa, axis=0))).sum()))
            components = []
            quality_views = []
            quality_view_lookup = {}

            def quality_view_id(m, terms):
                key = np.asarray(m, dtype=np.float32).tobytes()
                if key not in quality_view_lookup:
                    quality_view_lookup[key] = len(quality_views)
                    quality_views.append((np.array(m), np.asarray(terms)[:, [2, 1]]))
                return quality_view_lookup[key]

            if self.arm == "ActiveGS_UAV":
                original = simulator.has_missing_surface
                try:
                    simulator.has_missing_surface = False
                    util, _ = self.cal_utility(gm, vm, torch.tensor(ends), simulator)
                finally:
                    simulator.has_missing_surface = original
                # Native cal_view_scores has 0/0 for an all-inplace pool. Zero motion cost
                # in that case is the explicit finite-limit extension for both comparisons.
                if sum(lengths) < 1e-9:
                    scores = (
                        (util / util.sum()).cpu().numpy()
                        if float(util.sum()) > 0
                        else np.zeros(len(util))
                    )
                else:
                    scores = self.cal_view_scores(util, lengths).cpu().numpy()
                components = [dict(native_utility=float(v)) for v in util]
            else:
                # No map changes between proposal and ranking. Reuse the sampled surface
                # and its view cache, and score only prefixes eligible under the goal lock.
                if not self.compact:
                    self.prepare_terms()
                selectable = (
                    set(rl.eligible(candidates, self.mission, self.goal)[0]) if self.compact else None
                )
                scores = []
                for i, (c, p, length, rotation) in enumerate(
                    zip(candidates, paths, lengths, rotations)
                ):
                    if selectable is not None and i not in selectable:
                        scores.append(0.0)
                        components.append({})
                        continue
                    poses = p[np.linspace(0, len(p) - 1, min(4, len(p)), dtype=int)]
                    terms = [self.terms(m) for m in poses]
                    end = self.aggregate(*terms[-1])
                    # Eq. 6 separates the captured endpoint from virtual route samples.
                    # Retain the historical inclusive pooling for the older scoring modes.
                    virtual = terms[:-1] if self.explore else terms
                    if virtual:
                        ss = np.maximum.reduce([x[0] for x in virtual])
                        ff = np.logical_or.reduce([x[1] for x in virtual])
                        union = self.aggregate(ss, ff)
                    else:
                        union = np.zeros_like(end)
                    # Prefix follows the checked path to the same validated observation goal.
                    # Positive path length is geodesic advancement, gated by destination value.
                    gate = rf.progress_gate(c.get("region_meta"), self.step, self.region_state)
                    progress = float(
                        np.clip(c["full_route_m"] - c["remaining_route_m"], 0.0, 1.0) * gate
                    )

                    revisit = min(
                        1,
                        sum(
                            np.linalg.norm(p[-1, :3, 3] - h[:3, 3]) < 0.4
                            and np.degrees(np.arccos(np.clip(np.dot(p[-1, :3, 2], h[:3, 2]), -1, 1)))
                            < 30
                            for h in self.history[-40:]
                        )
                        / 4,
                    )
                    prefix_unknown = np.logical_or.reduce([unknown_visible(m) for m in poses])
                    goal_terms = gv.contribution(
                        c["goal_info"], prefix_unknown, c["remaining_route_m"], entropy_weights
                    )
                    trace_kwargs = dict(trace=False) if self.compact else {}
                    goal_terms.update(
                        sg.contribution(
                            goal_terms,
                            c["quality_info"],
                            [x[0] for x in terms],
                            [sg.directions(m, self.pts) for m in poses],
                            c["remaining_route_m"],
                            phase,
                            RES,
                            **trace_kwargs,
                        )
                    )
                    if self.explore and np.allclose(p[-1], c["goal"], atol=1e-5, rtol=0):
                        goal_terms["goal_bonus"] = 0.0
                    if not self.compact:
                        goal_terms["quality_prefix_view_ids"] = [
                            quality_view_id(m, t[0]) for m, t in zip(poses, terms)
                        ]
                    base_score = phase_score(
                        end, union, progress, length, rotation, revisit, self.policy
                    )
                    if opportunity_map is not None:
                        gain = opportunity_map.bonus(
                            p[-1], c["goal"], c["remaining_route_m"], c["goal_info"]["novelty"]
                        )
                        cost = self.routes.exploration_cost(
                            self.pose[:3, 3].numpy(), p, revisit, self.mission["mode"]
                        )
                        if self.prefer_local and self.mission["region_id"] is None:
                            # Account for the full distance to a new goal even if the
                            # first capture only traverses part of that route.
                            cost += self.routes.new_goal_cost(
                                c["full_route_m"], p[-1], self.history, phase
                            )
                        if inspection is not None:
                            cost += inspection.repair_cost(
                                c, phase, self.mission, self.routes, opportunity_map
                            )
                            if self.mission["region_id"] is None:
                                # Rank actual endpoint support above narrow views that
                                # see little of the local surface from a new direction.
                                gain += 0.24 * min(1.0, (end[1] + end[2]) * 1.6)
                                # Discounted reward for an opening beyond the prefix.
                                extra = max(
                                    0.0, opportunity_map(c["goal"]) - max(0.0, opportunity_map(p[-1]))
                                )
                                gain += (
                                    0.5
                                    * extra
                                    * c["goal_info"]["novelty"]
                                    / (1.0 + c["remaining_route_m"] / 6.0)
                                )
                        base_score += gain - cost
                        goal_terms.update(route_penalty=cost, unseen_bonus=gain)
                    elif self.routes is not None:
                        cost = self.routes.penalty(
                            self.step, self.pose[:3, 3].numpy(), p, revisit, self.mission["mode"]
                        )
                        base_score -= cost
                        goal_terms["route_penalty"] = cost
                    score = base_score + goal_terms["goal_bonus"]
                    scores.append(score)
                    components.append(
                        dict(
                            **goal_terms,
                            base_score=base_score,
                            goal_evaluation_index=c["goal_info"]["index"],
                            endpoint=end.tolist(),
                            path_union=union.tolist(),
                            progress_m=progress,
                            length_m=length,
                            rotation_deg=rotation,
                            revisit=revisit,
                            predicted_only=True,
                            progress_gate=gate,
                            raw_geodesic_progress_m=c["full_route_m"] - c["remaining_route_m"],
                            full_route_m=c["full_route_m"],
                            remaining_route_m=c["remaining_route_m"],
                            region_id=(
                                None if c.get("region_meta") is None else c["region_meta"]["region_id"]
                            ),
                        )
                    )
            assert np.isfinite(scores).all(), "Nonfinite utility; no silent random retry"
            trace_goal_before = None if self.goal is None else self.goal.copy()
            trace_goal_age_before = int(self.goal_age)
            eligible, release_reason = rl.eligible(candidates, self.mission, self.goal)
            if release_reason:
                rl.release(self.mission, self.step, release_reason)
                self.goal = None
                self.goal_age = 0
            from refine_quality_selection_v4 import restrict as restrict_quality

            # A visible opening can remain even after a local growth plateau.
            # Do not force a quality-only mission when a safe view can see new space.
            survey_phase = phase
            if opportunity_map is not None and phase == "refine" and self.mission["region_id"] is None:
                if any(opportunity_map(candidates[i]["goal"]) >= 0.10 for i in eligible):
                    survey_phase = "explore"
            eligible, quality_selection = restrict_quality(
                survey_phase, self.mission, eligible, candidates
            )
            room_decision = None
            if self.room_check is not None:
                prospective = None
                if self.check_return:
                    from room import price_return

                    prospective = price_return(
                        candidates, eligible, scores, self.history[-1][:3, 3], self.routes,
                        self.mission, opportunity_map,
                    )
                room_decision = self.room_check.rank(
                    candidates,
                    eligible,
                    scores,
                    self.history[-1][:3, 3],
                    self.history[0][2, 3],
                    self.step,
                    self.mission["region_id"] is not None,
                    opportunity_map,
                    self.visible,
                    self.K,
                    self.phase_evidence["window_complete"]
                    and self.phase_evidence["free_growth_last20"] < 100,
                )
                if prospective is not None:
                    room_decision["route"] = prospective
                if not np.isfinite(scores).all():
                    raise ValueError("Non-finite room inspection score")
            # During search, score all regions; once chosen its remaining route governs travel.
            selected = max(eligible, key=lambda i: float(scores[i]))
            path = paths[selected]
            goal = candidates[selected]["goal"]
            self.goal_age = (
                self.goal_age + 1
                if self.goal is not None and np.linalg.norm(goal - self.goal) < 1e-5
                else 0
            )
            self.goal = goal.copy()
            original_length = lengths[selected]
            if self.routes is not None:
                # The endpoint, map update and goal lock do not change during smoothing.
                from route_cost import shorten

                path = shorten(self.pose.numpy(), path, self.safe_segment, self.feasible, linear_motion)
                lengths[selected] = rl.route_length(self.pose.numpy(), path)
                self.routes.record(self.pose[:3, 3].numpy(), path)
            chosen_meta = candidates[selected].get("region_meta")
            self.region_goal = chosen_meta
            if chosen_meta:
                rl.start(
                    self.mission,
                    self.step,
                    chosen_meta["region_id"],
                    goal,
                    candidates[selected]["full_route_m"],
                )
                self.mission["mode"] = "observe" if rl.arrived(path[-1], goal) else "travel"
            endfront = (
                components[selected]["endpoint"][3] * self.policy["frontier_endpoint_weight"]
                + components[selected]["path_union"][3] * self.policy["frontier_union_weight"]
            )
            self.region_state["recent_frontier_utilities"] = (
                self.region_state["recent_frontier_utilities"] + [float(endfront)]
            )[-10:]
            selected_region = None if chosen_meta is None else by_region.get(chosen_meta["region_id"])
            if selected_region is not None:
                pts = chosen_meta["region_points"]
                end_visible = (
                    int(self.visible(path[-1], pts)[0].sum()) if rl.arrived(path[-1], goal) else 0
                )
                if selected_region.get("kind") == "quality":
                    self.quality_state["pending"] = dict(
                        region_id=selected_region["id"],
                        patch_key=selected_region["patch_key"],
                        step=self.step,
                        arrived=bool(end_visible > 0),
                        endpoint_pose=path[-1].tolist(),
                    )
                    self.region_state["pending"] = dict(
                        region_id=None,
                        step=self.step,
                        free_before=int(self.free.sum()),
                        unknown_ids=[],
                        endpoint_visible=0,
                        travel_progress=lengths[selected],
                    )
                else:
                    self.region_state["pending"] = rf.make_pending(
                        selected_region,
                        self.region_state,
                        self.step,
                        int(self.free.sum()),
                        unknown,
                        self.dim,
                        end_visible,
                        lengths[selected],
                    )
            else:
                # Still track actual global gain for diagnostic completeness; no arbitrary-goal reward.
                self.region_state["pending"] = dict(
                    region_id=None,
                    step=self.step,
                    free_before=int(self.free.sum()),
                    unknown_ids=[],
                    endpoint_visible=0,
                    travel_progress=lengths[selected],
                )
            # Keep the regional mission until the next actual RGBD confirms arrival outcome.
            remaining = phase_path_check(goal)
            self.phase_state["travel_goal"] = (
                dict(goal=goal.tolist(), remaining=remaining) if remaining is not None else None
            )
            if self.compact:
                record = dict(
                    step=self.step,
                    current_pose=self.pose.numpy().tolist(),
                    executed_path=path.tolist(),
                    length_m=lengths[selected],
                    unsmoothed_m=original_length,
                    **({"room_check": room_decision} if room_decision is not None else {}),
                    **(
                        {
                            "repair_patch": (chosen_meta or {}).get("quality_patch"),
                            "target_xyz": (
                                selected_region["center"].tolist()
                                if chosen_meta and chosen_meta.get("region_kind") == "quality"
                                else None
                            ),
                        }
                        if inspection is not None
                        else {}
                    ),
                    goal_after=goal.tolist(),
                    selected_region_id=None if chosen_meta is None else chosen_meta["region_id"],
                    mission_mode=self.mission["mode"],
                    phase=phase,
                    arrival_predicted=rl.arrived(path[-1], goal),
                    candidate_count=len(candidates),
                    eligible_count=len(eligible),
                    selected=selected,
                    selected_score=float(scores[selected]),
                    route_penalty=components[selected].get("route_penalty", 0.0),
                    unseen_bonus=components[selected].get("unseen_bonus", 0.0),
                    observed_free_voxels=int(self.free.sum()),
                    known_surface_cells=len(self.surface),
                    all_segments_checked=True,
                    reference_inputs_used=False,
                    unselected_rgbd_queries=0,
                    planner_seconds=time.time() - t0,
                )
            else:
                record = dict(
                    step=self.step,
                    arm=self.arm,
                    experiment_policy="region_frontier_probability_unknown_v1",
                    phase_evidence=self.phase_evidence,
                    qualification_policy_offset=int(os.environ.get("R1_UAV_POLICY_OFFSET", "0")),
                    policy_schedule=self.policy,
                    candidate_count=len(candidates),
                    selected=selected,
                    scores=[float(v) for v in scores],
                    components=components,
                    endpoints=ends.tolist(),
                    executed_path=path.tolist(),
                    length_m=lengths[selected],
                    observed_free_voxels=int(self.free.sum()),
                    known_surface_cells=len(self.surface),
                    pitch_choices=list(PITCHES),
                    all_segments_checked=True,
                    reference_inputs_used=False,
                    unselected_rgbd_queries=0,
                    motion="observed 3-D graph/polyline; current cell exception only",
                    planner_seconds=time.time() - t0,
                )
                record.update(
                    frontier_definition="free_adjacent_probability_unknown_6_v1",
                    unknown_definition="free_thres < p_occupied < occ_thres",
                    region_schema="observed_region_frontier_v1",
                    regions=region_records,
                    region_outcome=region_outcome,
                    relocating=relocating,
                    selected_region_id=None if chosen_meta is None else chosen_meta["region_id"],
                    candidate_region_ids=[
                        None if c.get("region_meta") is None else c["region_meta"]["region_id"]
                        for c in candidates
                    ],
                    region_parameters=rf.CONFIG,
                )
                record.update(
                    trace_schema="prefix_candidates_v1",
                    current_pose=self.pose.numpy().tolist(),
                    candidate_paths=[p.tolist() for p in paths],
                    candidate_goals=[c["goal"].tolist() for c in candidates],
                    eligible_indices=eligible,
                    goal_before=None if trace_goal_before is None else trace_goal_before.tolist(),
                    goal_age_before=trace_goal_age_before,
                    goal_after=None if self.goal is None else self.goal.tolist(),
                    goal_age_after=int(self.goal_age),
                    frontier_sample=self.front_sample.tolist(),
                    execution_semantics="planned safe polyline; native simulator observes only selected endpoint, not intermediate physical flight",
                )
                record.update(
                    region_lock_schema=rl.SCHEMA,
                    mission_before=mission_before,
                    mission_after=json.loads(json.dumps(self.mission)),
                    route_feedback=route_feedback,
                    arrival_predicted=rl.arrived(path[-1], goal),
                    prefix_horizons=rl.CONFIG,
                    actual_feedback_mode="arrival_only_unknown_or_quality_gain; travel_remaining_route",
                    candidate_remaining_routes=[c["remaining_route_m"] for c in candidates],
                    candidate_full_routes=[c["full_route_m"] for c in candidates],
                )
                record.update(
                    goal_value_schema=gv.SCHEMA,
                    goal_value_config=gv.CONFIG,
                    goal_unknown_pool=dict(
                        ids=unknown_ids.tolist(),
                        probabilities=unknown_probability.tolist(),
                        population=unknown_population,
                        sampling="deterministic ascending flattened ids, max256; no extrapolation; boundary entropy opportunity proxy",
                    ),
                    goal_evaluations=goal_evaluations,
                    selection_without_goal_bonus=max(
                        eligible, key=lambda i: components[i]["base_score"]
                    ),
                    target_value_used_before_lock=True,
                )
                record["refine_quality_selection"] = quality_selection
                record.update(
                    surface_goal_schema=sg.SCHEMA,
                    surface_goal_config=sg.CONFIG,
                    surface_sample_points=self.pts.tolist(),
                    surface_sample_rows=self.rows,
                    quality_outcome=self.quality_outcome,
                    refine_v2_opportunity=opportunity,
                    refine_v2_travel=travel,
                    refine_v2_phase=phase,
                )
                qdir = self.out / "quality_view_terms"
                qdir.mkdir(exist_ok=True)
                qfile = qdir / f"{self.step:04d}.npz"
                assert not qfile.exists()
                np.savez_compressed(
                    qfile,
                    poses=np.asarray([x[0] for x in quality_views]),
                    terms=np.asarray([x[1] for x in quality_views]),
                )
                record["quality_view_terms"] = dict(
                    file=str(qfile),
                    sha256=hashlib.sha256(qfile.read_bytes()).hexdigest(),
                    count=len(quality_views),
                )
            d = self.out / "uav_decisions"
            d.mkdir(exist_ok=True)
            (d / f"{self.step:04d}.json").write_text(
                json.dumps(record, indent=None if self.compact else 2)
            )
            self.pose = torch.tensor(path[-1])
            recorder.update_time("planning", record["planner_seconds"])
            recorder.update_time("flight", lengths[selected] / self.flight_speed)
            recorder.update_path(torch.tensor(path), lengths[selected])
            return torch.tensor(path)

    return UAV()
