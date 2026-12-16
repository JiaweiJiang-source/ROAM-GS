"""Record completed mapping steps and save snapshots at requested mission times."""

from pathlib import Path
import contextlib, hashlib, json, os, time
import numpy as np


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(8388608), b""):
            h.update(b)
    return h.hexdigest()


def put(p, v):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_suffix(".tmp")
    t.write_text(json.dumps(v, indent=2))
    t.replace(p)


class Mission:
    def __init__(self, method, out):
        assert method in ["roam", "activegs", "trace"]
        self.method = method
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.start = float(os.environ.get("TASK_MISSION_START_MONOTONIC", time.monotonic()))
        self.epoch = time.time()
        self.seconds = float(os.environ.get("MISSION_SECONDS", "5400"))
        self.qual = int(os.environ.get("QUALIFICATION_OBSERVATIONS", "0"))
        self.targets = [50, 100, 300, 500]
        self.limit = int(os.environ.get("OBSERVATION_BUDGET", "500"))
        self.saved = set()
        self.rows = []
        self.paths = []
        self.last = 0.0
        self.snapshot_count = 0
        self.optimizer_updates = 0
        self.admitted_B = 0
        self._active_mapping = False
        self.expected = 20 if method == "roam" else 10 if method == "activegs" else None
        self.model = None
        self.last_admitted_row = None
        put(
            self.out / "MISSION_START.json",
            dict(
                epoch=self.epoch,
                monotonic=self.start,
                limit_s=self.seconds,
                frame_limit=self.limit,
                qualification_observations=self.qual,
                method=method,
                seed=int(os.environ["BASELINE_SEED"]),
                queue_excluded=True,
                posthoc_excluded=True,
                checkpoint_observations=self.targets,
                timing_includes_initialization_planning_sensor_mapping_saving=True,
                snapshot_boundary="exact requested O after original native mapping; no later model backfill",
            ),
        )

    def elapsed(self):
        return time.monotonic() - self.start

    def alive(self):
        return (
            self.elapsed() < self.seconds
            and len(self.rows) < self.limit
            and (not self.qual or len(self.rows) < self.qual)
        )

    def path(self, path, kind="native_planned_path"):
        a = path.detach().cpu().numpy() if hasattr(path, "detach") else np.asarray(path)
        with (self.out / "PATHS.jsonl").open("a") as f:
            f.write(json.dumps(dict(elapsed_s=self.elapsed(), kind=kind, c2w=a.tolist())) + "\n")

    def record(self, obs, pose, O, B, U, distance=None):
        assert int(O) == len(self.rows) + 1 and 0 <= int(B) <= int(O) and int(U) == self.optimizer_updates
        if self.expected is not None:
            assert int(O) == int(B) == self.admitted_B and int(U) == self.expected * int(B)
        elapsed = self.elapsed()
        row = dict(
            O=int(O),
            B=int(B),
            U=int(U),
            elapsed_s=elapsed,
            epoch=time.time(),
            interval_s=elapsed - self.last,
            cumulative_observation_fps=O / elapsed,
            observation=obs,
            world_c2w=np.asarray(pose).tolist(),
            distance_m=distance,
        )
        self.rows.append(row)
        self.last = elapsed
        with (self.out / "MISSION_TIMELINE.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        put(self.out / "MISSION_STATUS.json", dict(state="running", **row))

    def _pending(self, O, force):
        if self.qual:
            if not self.saved:
                return [("QFIRST", None)]
            return [("QLAST", None)] if force and "QLAST" not in self.saved else []
        missed = [t for t in self.targets if t < O and f"O{t:04d}" not in self.saved]
        assert not missed, ("No late checkpoint backfill", O, missed)
        due = [t for t in self.targets if O == t and f"O{t:04d}" not in self.saved]
        if due:
            return [(f"O{due[0]:04d}", due[0])]
        if force and O < self.limit and "FINAL_EARLY" not in self.saved:
            return [("FINAL_EARLY", None)]
        return []

    def snapshot(self, model, O, B, U, force=False):
        assert O == len(self.rows) and 0 < B <= O and U == self.optimizer_updates
        if self.expected is not None:
            assert B == self.admitted_B and U == self.expected * B
        self.model = model
        self.admitted_B = int(B)
        elapsed = self.elapsed()
        pending = self._pending(O, force)
        if not pending:
            return
        import torch, random
        from PIL import Image
        from utils.operations import GaussianRenderer

        before = (
            random.getstate(),
            np.random.get_state(),
            torch.get_rng_state().clone(),
            [x.clone() for x in torch.cuda.get_rng_state_all()],
        )
        name, target = pending[0]
        d = self.out / "snapshots" / name
        d.mkdir(parents=True, exist_ok=False)
        if self.method in ["activegs", "roam"]:
            from threshold_hooks import gaussian_payload

            torch.save(gaussian_payload(model), d / "model.pt")
        else:
            model.save(str(d), "native")
            (d / "map_native.th").rename(d / "model.pt")
        replay_row = self.last_admitted_row or self.rows[-1]
        obs = replay_row.get("observation", replay_row)
        world = np.asarray(replay_row.get("world_c2w", self.rows[-1]["world_c2w"]), dtype=np.float32)
        with np.load(obs.get("file") or obs["observation"]["file"], allow_pickle=False) as n:
            K = n["K"].copy()
        normalized = K / np.array([[512, 512, 512], [512, 512, 512], [1, 1, 1]])
        with torch.no_grad():
            rgb = (
                GaussianRenderer(
                    torch.tensor(world, device="cuda")[None],
                    torch.tensor(normalized, device="cuda", dtype=torch.float32)[None],
                    model.get_attr(),
                    model.background_color,
                    (model.scene_near, model.scene_far),
                    (512, 512),
                    torch.device("cuda"),
                )
                .render_view_all()[0][0]
                .detach()
                .clamp(0, 1)
                .permute(1, 2, 0)
                .cpu()
                .numpy()
            )
        Image.fromarray((rgb * 255).round().astype("uint8")).save(d / "NATIVE_REPLAY.png")
        put(
            d / "NATIVE_REPLAY.json",
            dict(
                world_c2w=world.tolist(), observation=obs, native_png_sha256=sha(d / "NATIVE_REPLAY.png")
            ),
        )
        if hasattr(self, "voxel_provider"):
            v = self.voxel_provider()
            keys = [
                "voxel_centers",
                "dim",
                "size",
                "bbox",
                "voxel_lo",
                "unexplored_mask",
                "planning_mask",
                "roi_mask",
            ]
            arrays = {k: getattr(v, k).detach().cpu().numpy() for k in keys}
            arrays.update(
                unknown=v.unknown_mask.detach().cpu().numpy(),
                occupied=v.occ_mask.detach().cpu().numpy(),
                free=v.free_mask.detach().cpu().numpy(),
                frontier=v.frontier_mask.detach().cpu().numpy(),
                free_threshold=float(v.free_thres),
                occ_threshold=float(v.occ_thres),
            )
            np.savez_compressed(d / "VOXEL_MAP.npz", **arrays)
            put(
                d / "VOXEL_RECEIPT.json",
                dict(
                    sha256=sha(d / "VOXEL_MAP.npz"),
                    source="actual native internal probability arrays",
                    O=O,
                    B=B,
                    U=U,
                ),
            )
        prefix = (self.out / "MISSION_TIMELINE.jsonl").read_bytes()
        assert len(prefix.splitlines()) == O
        (d / "MISSION_TIMELINE_PREFIX.jsonl").write_bytes(prefix)
        after = (
            random.getstate(),
            np.random.get_state(),
            torch.get_rng_state(),
            torch.cuda.get_rng_state_all(),
        )
        assert (
            before[0] == after[0]
            and before[1][0] == after[1][0]
            and np.array_equal(before[1][1], after[1][1])
            and before[1][2:] == after[1][2:]
            and torch.equal(before[2], after[2])
            and all(torch.equal(x, y) for x, y in zip(before[3], after[3]))
        )
        put(
            d / "RECEIPT.json",
            dict(
                method=self.method,
                O=int(O),
                B=int(B),
                U=int(U),
                actual_completed_optimizer_steps=self.optimizer_updates,
                elapsed_s=elapsed,
                target_O=target,
                target_seconds=None,
                overshoot_seconds=None,
                recorded_path_m=self.rows[-1]["distance_m"],
                model=str(d / "model.pt"),
                model_sha256=sha(d / "model.pt"),
                native_replay_png_sha256=sha(d / "NATIVE_REPLAY.png"),
                RNG_unchanged=True,
                forced=force,
                snapshot_seconds=self.elapsed() - elapsed,
                metric_available=False,
                timeline_sha256=hashlib.sha256(prefix).hexdigest(),
                closed_native_update=True,
            ),
        )
        (d / "READY").write_text(sha(d / "RECEIPT.json"))
        self.saved.add(name)
        self.snapshot_count += 1

    def finish(self, reason):
        put(
            self.out / "MISSION_END.json",
            dict(
                reason=reason,
                elapsed_s=self.elapsed(),
                requested_seconds=self.seconds,
                O=len(self.rows),
                actual_B=self.admitted_B,
                actual_U=self.optimizer_updates,
                last=self.rows[-1] if self.rows else None,
                snapshots=self.snapshot_count,
                saved_snapshots=sorted(self.saved),
                observation_limit=self.limit,
                qualification=bool(self.qual),
                missing_checkpoints_O=[t for t in self.targets if f"O{t:04d}" not in self.saved],
            ),
        )

    @contextlib.contextmanager
    def mapping_update(self):
        yield

    def bind_native(self, mapper):
        original = mapper.init_map

        def init(*a, **kw):
            result = original(*a, **kw)
            self._bind_gaussian(mapper.gaussian_map)
            return result

        mapper.init_map = init

    def _bind_gaussian(self, gm):
        original_init = gm.init_training

        def initialized(*args, **kwargs):
            value = original_init(*args, **kwargs)

            def completed(optimizer, args, kwargs):
                assert self._active_mapping, "optimizer step outside original native mapping"
                self.optimizer_updates += 1
                self.last_optimizer = optimizer

            gm.optimizer.register_step_post_hook(completed)
            return value

        gm.init_training = initialized
        name = "train" if self.method == "trace" else "update"
        original = getattr(gm, name)

        def update(*args, **kwargs):
            assert not self._active_mapping
            before = self.optimizer_updates
            self._active_mapping = True
            try:
                value = original(*args, **kwargs)
                delta = self.optimizer_updates - before
                expected = (
                    int(kwargs.get("steps", args[0] if args else -1))
                    if self.method == "trace"
                    else self.expected
                )
                assert delta == expected, ("actual completed optimizer steps", delta, expected)
                if self.method != "trace":
                    self.admitted_B += 1
                with (self.out / "OPTIMIZER_ADMISSIONS.jsonl").open("a") as f:
                    f.write(
                        json.dumps(
                            dict(
                                B=self.admitted_B,
                                before_U=before,
                                after_U=self.optimizer_updates,
                                actual_delta=delta,
                                native_method=self.method,
                            )
                        )
                        + "\n"
                    )
                return value
            finally:
                self._active_mapping = False

        setattr(gm, name, update)

    def bind_trace(self, gm, voxel):
        self._bind_gaussian(gm)
        self.voxel_provider = lambda: voxel

    @property
    def witness(self):
        return self

    last_optimizer = None
