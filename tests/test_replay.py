"""CPU checks for the offline replay and the shared virtual camera."""

import json
from pathlib import Path
import sys
import subprocess
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))
from trajectory import describe, decision_reader
from replay import Route, basis, get_trace, growth_seconds, orbit, project, schedule
from saved_views import ready_views, select_views


class Replay(unittest.TestCase):
    def test_auto_budget_uses_ready_checkpoints(self):
        with tempfile.TemporaryDirectory() as folder:
            run, other = Path(folder) / "run", Path(folder) / "other"
            with self.assertRaisesRegex(ValueError, "No ready"):
                select_views(run)
            for root, tags in ((run, ["O0017", "O0311", "O10000", "O0000", "Old", "O3"]),
                               (other, ["O0017", "O0311", "O0500"])):
                for tag in tags:
                    cp = root / "checkpoints" / tag
                    cp.mkdir(parents=True)
                    (cp / "READY").touch()
            (run / "checkpoints" / "O10001").mkdir()
            self.assertEqual(ready_views(run), {17, 311, 10000})
            self.assertEqual(select_views(run), 10000)
            self.assertEqual(select_views(run, compare=other), 311)
            self.assertEqual(select_views(run, 17, other), 17)
            with self.assertRaisesRegex(ValueError, "unavailable"):
                select_views(run, 500, other)
            with self.assertRaisesRegex(ValueError, "No shared"):
                select_views(run, compare=Path(folder) / "empty")
            with self.assertRaisesRegex(ValueError, "positive"):
                select_views(run, 0)

    def test_trajectory_prefix_can_use_a_later_checkpoint(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            cp = run / "checkpoints" / "O0002"
            cp.mkdir(parents=True)
            (cp / "READY").touch()
            pose = np.eye(4).tolist()
            (cp / "TIMELINE.json").write_text(json.dumps([dict(world_c2w=pose, path_m=0)] * 2))
            (run / "uav_decisions").mkdir()
            (run / "uav_decisions/0001.json").write_text(json.dumps(dict(
                executed_path=[pose], all_segments_checked=True, unselected_rgbd_queries=0
            )))
            script = Path(__file__).resolve().parents[1] / "evaluation/trajectory.py"
            cmd = [sys.executable, str(script), "--run", str(run)]
            for count, options in [(1, ["--views", "1"]), (2, [])]:
                out = run / f"{count}.json"
                cache = run / f"{count}.npz"
                subprocess.check_output(cmd + options + ["--output", str(out), "--save-path", str(cache)])
                self.assertEqual(json.loads(out.read_text())[0]["views"], count)
                with np.load(cache, allow_pickle=False) as trace:
                    self.assertEqual(len(trace["poses"]), count)
                    self.assertEqual(len(trace["ends"]), count)
                    self.assertEqual(trace["ends"][-1] + 1, len(trace["xyz"]))

    def test_timing_for_custom_budgets(self):
        self.assertEqual(growth_seconds(300, 30, None), 24)
        for views in (1, 37, 720, 721, 1024):
            self.assertGreaterEqual(round(growth_seconds(views, 30, None) * 30), views)
        self.assertEqual(growth_seconds(37, 20, 2.0), 2)
        for value in (0, 1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                growth_seconds(37, 20, value)

    def test_route_keeps_corners_and_returns(self):
        poses = np.repeat(np.eye(4)[None], 3, axis=0)
        poses[1, :3, 3] = [1, 1, 0]
        poses[2, :3, :3] = np.diag([-1, -1, 1])
        path = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [1, 1, 0], [1, 0, 0], [0, 0, 0]])
        track = Route(poses, path, [0, 2, 5])
        pts, _, _ = track.sample(0.75, 6)
        np.testing.assert_allclose(pts, [[0, 0, 0], [1, 0, 0], [1, 0.5, 0]])
        pts, u, rot = track.sample(2, 1.5)
        np.testing.assert_allclose(pts, [[1, 0.5, 0], [1, 0, 0], [0, 0, 0]])
        np.testing.assert_allclose(u, [0, 1 / 3, 1])
        np.testing.assert_allclose(rot, poses[2, :3, :3], atol=1e-12)

    def test_decision_parser_and_fallback(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "step.json"
            path.write_text(
                json.dumps(
                    dict(
                        executed_path=[np.eye(4).tolist()],
                        all_segments_checked=True,
                        unselected_rgbd_queries=0,
                        extra=[12, 22],
                    )
                )
            )
            result = decision_reader()(path)
            with patch.dict(sys.modules, {"msgspec": None}):
                self.assertEqual(decision_reader()(path), result)
            self.assertEqual(result, ([np.eye(4).tolist()], True, 0))

    def test_stationary_capture_accounting(self):
        poses = np.repeat(np.eye(4)[None], 5, axis=0)
        poses[1:, :3, :3] = np.diag([-1, -1, 1])
        poses[3:, 0, 3] = 1
        s = describe(poses, poses[:, :3, 3])
        self.assertEqual(s["stationary_steps"], 3)
        self.assertEqual(s["turns_in_place"], 1)
        self.assertEqual(s["consecutive_same_pose"], 2)
        self.assertEqual(s["first_consecutive_same_pose"], 3)
        self.assertIsNone(describe(poses[:2], poses[:2, :3, 3])["first_consecutive_same_pose"])

    def test_static_and_rotation_only(self):
        poses = np.repeat(np.eye(4)[None], 2, axis=0)
        poses[1, :3, :3] = np.diag([-1, -1, 1])
        for n in (1, 2):
            tr = Route(poses[:n], np.zeros((n, 3)), np.arange(n))
            pts, u, rot = tr.sample(n - 1, 0.0)
            np.testing.assert_allclose(rot, poses[n - 1, :3, :3], atol=1e-12)
            self.assertTrue(np.isfinite(u).all() and not np.any(pts))

    def test_schedule_preserves_all_frames(self):
        for count, frames in [(500, 660), (100, 100), (1, 5)]:
            seq = list(schedule(count, frames, 60))
            self.assertEqual({int(t + 1e-9) + 1 for t, _ in seq}, set(range(1, count + 1)))
            self.assertEqual(seq[0], (0, 0))
            self.assertEqual(seq[-1], (count - 1, 1))
            self.assertTrue(all(t == count - 1 for t, _ in seq[-60:]))
        with self.assertRaises(ValueError):
            list(schedule(10, 9, 0))

    def test_orbit_fits_both_maps(self):
        np.testing.assert_allclose(np.linalg.det(basis(175, 35)), 1.0)
        xyz = np.array([[x, y, z] for x in (-4, 9) for y in (-3, 5) for z in (0, 2)])
        size = np.array([1024, 900])
        camera = orbit(xyz, xyz, size, -55, 80, 38)
        for t in np.linspace(0, 1, 20):
            pixels = project(xyz, camera(t))
            self.assertTrue((pixels >= 0).all() and (pixels < size).all())

    def test_trace_cache_matches_pose_and_distance(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            cp = run / "checkpoints/O0002"
            cp.mkdir(parents=True)
            poses = np.repeat(np.eye(4)[None], 3, axis=0)
            poses[:, 0, 3] = [0, 1, 3]
            rows = [dict(path_m=i, world_c2w=q.tolist()) for i, q in enumerate(poses[:2])]
            (cp / "TIMELINE.json").write_text(json.dumps(rows))
            cache = run / "trace.npz"
            np.savez(cache, poses=poses, xyz=poses[:, :3, 3], ends=np.arange(3))
            self.assertEqual(len(get_trace(run, 2, cache)[1]), 2)
            rows[-1]["path_m"] = 4
            (cp / "TIMELINE.json").write_text(json.dumps(rows))
            with self.assertRaises(AssertionError):
                get_trace(run, 2, cache)
