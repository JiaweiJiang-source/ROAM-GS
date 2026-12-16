"""Run with python -m unittest discover -s tests in the project environment."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / name) for name in ("roamgs", "tools", "native/ActiveGS", "evaluation")]

from route_cost import RouteHistory, samples, shorten
from uav_planner import interior_prefix, linear_motion, pose_matrix, segment_cells
from exploration import Exploration, MissingReturns
from growth import by_coverage, distances
from fast_planner import clear_rays
from fast_path import _search, mask_graph, nearest_distance
from refine_controller import advance


class Protocol(unittest.TestCase):
    def test_registered_scene_assets_and_defaults(self):
        for filename in sorted((ROOT / "configs" / "scenes").glob("*.json")):
            spec = json.loads(filename.read_text())
            with self.subTest(filename=filename), tempfile.TemporaryDirectory() as folder:
                folder = Path(folder)
                scene = spec["scene"]
                for field in ("mesh_path", "scene_dataset_config", "scene_id"):
                    if field in scene and (field != "scene_id" or "scene_dataset_config" not in scene):
                        f = folder / scene[field]
                        f.parent.mkdir(exist_ok=True, parents=True)
                        f.touch()
                for field in (
                    "render_asset",
                    "semantic_descriptor_filename",
                    "semantic_asset",
                    "nav_asset",
                ):
                    if field in spec.get("stage", {}):
                        f = folder / spec["stage"][field]
                        f.parent.mkdir(exist_ok=True, parents=True)
                        f.touch()
                cmd = [
                    sys.executable,
                    str(ROOT / "run.py"),
                    "--check-data",
                    "--scene",
                    filename.stem,
                    "--data-root",
                    str(folder),
                    "--output",
                    str(folder / "out"),
                ]
                replica = spec["source_protocol"] == "replica10"
                cfg = json.loads(subprocess.check_output(cmd))
                self.assertEqual(cfg["protocol"], "replica10" if replica else "paper10")
                self.assertEqual(cfg["mode"], "reference" if replica else "room-route")
                self.assertEqual(cfg["optimizer_steps"], 10)
                self.assertEqual(cfg["initial_pose"], spec["initial_pose"])
                self.assertEqual(cfg["depth_range_m"], [0.1, 5.0])
                if replica:
                    paper = filename.stem in ("replica-office0", "replica-office1", "replica-room0")
                    self.assertEqual(cfg["views"], 200 if paper else 80)
                else:
                    self.assertEqual((cfg["seed"], cfg["views"]), (23, 300))
                    self.assertEqual(cfg["checkpoints"], list(range(25, 301, 25)))
                    cfg = json.loads(
                        subprocess.check_output(
                            cmd + ["--views", "7", "--checkpoints", "5", "3", "5", "--seed", "46"]
                        )
                    )
                    self.assertEqual((cfg["seed"], cfg["checkpoints"]), (46, [3, 5, 7]))
                    self.assertEqual(cfg["initial_pose"], spec["initial_pose"])
                    if filename.stem == "hm813":
                        explicit = json.loads(
                            subprocess.check_output(
                                cmd
                                + ["--views", "300", "--checkpoints", "100", "150"]
                            )
                        )
                        self.assertEqual(
                            (explicit["mode"], explicit["optimizer_steps"], explicit["checkpoints"]),
                            ("room-route", 10, [100, 150, 300]),
                        )
                        experiment = [sys.executable, str(ROOT / "tools/run_experiment.py"), *cmd[2:]]
                        legacy = json.loads(
                            subprocess.check_output(experiment + ["--protocol", "table1-20"])
                        )
                        self.assertEqual(
                            (legacy["protocol"], legacy["optimizer_steps"], legacy["seed"]),
                            ("legacy20", 20, 46),
                        )
                        short = json.loads(
                            subprocess.check_output(
                                cmd + ["--checkpoints", "25", "50"]
                            )
                        )
                        self.assertEqual((short["seed"], short["checkpoints"]), (23, [25, 50, 300]))

    def test_splits(self):
        for f in (ROOT / "evaluation" / "splits").glob("*.json"):
            spec = json.loads((ROOT / "configs" / "scenes" / f.name).read_text())
            manifest = json.loads(f.read_text())
            self.assertEqual(manifest["scene"], spec["scene"]["scene_name"])
            self.assertEqual(manifest["camera_sha256"], spec["reference_camera_sha256"])
            self.assertEqual(len({v["original_index"] for v in manifest["views"]}), 3000)
            self.assertEqual(len({tuple(v["pose"][k] for k in "xyz") for v in manifest["views"]}), 750)

    def test_zero_support_sampler(self):
        import torch
        from types import SimpleNamespace
        from mapping.utils import WeightedSampler

        frame = {k: torch.tensor(1.0) for k in ("rgb", "depth", "extrinsic", "intrinsic")}
        sampler = WeightedSampler(SimpleNamespace(active_size=3, batch_size=8), [frame] * 12)
        for n in (0, 1, 4, 5, 8):
            weights = torch.zeros(12)
            weights[:n] = 1
            _, ids = sampler.next_frames(weights)
            self.assertEqual(len(set(ids)), 8)
            self.assertTrue(set(range(9, 12)).issubset(ids))
            if n <= 5:
                self.assertTrue(set(range(n)).issubset(ids))
            else:
                self.assertTrue(set(ids[3:]).issubset(range(n)))


class Planner(unittest.TestCase):
    def test_blocked_corner_has_an_alternate_route(self):
        mask = np.ones((3, 3, 1), dtype=bool)
        mask[0, 1, 0] = False
        dirs = np.array([(x, y, 0) for x in (-1, 0, 1) for y in (-1, 0, 1) if x or y])
        w = np.linalg.norm(dirs, axis=1)
        nodes, index, offsets, edges, weights = mask_graph(mask, dirs, w, True)
        paths, lengths = _search(offsets, edges, weights, np.zeros(len(nodes)), index[0], index[-1:])
        self.assertAlmostEqual(lengths[0], 2 + np.sqrt(2))
        p = nodes[paths[0]] + 0.5
        for a, b in zip(p, p[1:]):
            self.assertTrue(all(mask[cell] for cell in segment_cells(a, b, np.zeros(3), np.ones(3))))

    def test_safe_capture_prefix(self):
        # A diagonal graph step can put a prefix exactly on a cell corner.
        route = np.array([pose_matrix([x, x, 0.5], 0, 0) for x in (0.5, 1, 1.5, 2, 2.5)])
        counts = [interior_prefix(route, n, np.zeros(3), np.ones(3)) for n in range(1, 6)]
        self.assertEqual(counts, [1, 1, 3, 3, 5])

    def test_missing_returns_only_affect_view_value(self):
        shape = (12, 12, 12)
        origin = np.zeros(3)
        size = np.full(3, 0.2)
        centers = (np.indices(shape).reshape(3, -1).T + 0.5) * size
        occupied = np.zeros(shape, dtype=bool)
        unseen = np.zeros(shape, dtype=bool)
        unseen[6:] = True
        missing = np.ones((32, 32), dtype=bool)
        pose = pose_matrix([0.3, 1.2, 1.2], 0, 0)
        k = np.array([[0.866, 0, 0.5], [0, 0.866, 0.5], [0, 0, 1]])
        memory = MissingReturns(shape)
        scores = []
        for _ in range(3):
            grid = Exploration(origin, size, k, occupied, unseen, memory.attempts)
            scores.append(grid(pose))
            memory.update(centers, pose, k, missing, unseen)
        self.assertGreater(scores[0], 0)
        self.assertLess(scores[-1], scores[0])
        self.assertFalse(occupied.any())
        self.assertTrue(unseen[6:].all())
        self.assertFalse(memory.attempts[:6].any())
        occupied[4] = True
        blocked = Exploration(origin, size, k, occupied, unseen, memory.attempts)
        self.assertEqual(blocked(pose), 0)

    def test_coverage_cost_respects_commitment(self):
        h = RouteHistory(500)
        a, b, c = [pose_matrix([x, 0, 0], 0, 0) for x in (0, 6, 12)]
        h.record(a[:3, 3], b[None])

        def cost(end, mode):
            return h.exploration_cost(b[:3, 3], end[None], 0, mode)

        self.assertGreater(cost(a, "search"), cost(c, "search"))
        self.assertEqual(cost(a, "travel"), 0)

    def test_local_repair_cost(self):
        p = pose_matrix([0, 0, 0], 0, 0)
        q = pose_matrix([0, 0, 0], 90, 0)
        cost = RouteHistory.new_goal_cost
        self.assertGreater(cost(0, p, [p], "refine"), cost(0, q, [p], "refine"))
        self.assertGreater(cost(6, q, [], "refine"), cost(1, q, [], "refine"))
        self.assertEqual(cost(10, q, [], "explore"), cost(30, q, [], "explore"))

    def test_graph_matches_native_edges(self):
        from mapping.voxel_map import VoxelGrpah

        rng = np.random.default_rng(23)
        size = np.array([0.2, 0.17, 0.18])
        dim = np.array([8, 7, 9])
        graph = VoxelGrpah(size, dim, None)
        for density in (0.0, 0.01, 0.25, 0.75, 0.85, 0.05, 0.0):
            mask = rng.random(tuple(dim)) < density
            graph.update_graph(mask)
            nodes, lookup, ptr, nbr, weights = mask_graph(
                mask, graph.directions, graph.direction_distances
            )
            self.assertEqual(list(map(tuple, nodes)), sorted(graph.dense_graph))
            for i, xyz in enumerate(nodes):
                self.assertEqual(i, lookup[np.ravel_multi_index(xyz, dim)])
                got = {tuple(nodes[nbr[j]]): weights[j] for j in range(ptr[i], ptr[i + 1])}
                self.assertEqual(got, dict(graph.dense_graph[tuple(xyz)]))
        for dtype in (np.float32, np.float64):
            p = rng.normal(size=(300, 3)).astype(dtype)
            q = rng.normal(size=(51, 3)).astype(dtype)
            expected = np.linalg.norm(q[None] - p[:, None], axis=2).min(axis=1)
            np.testing.assert_allclose(nearest_distance(p, q), expected, rtol=1e-7, atol=0)

    def test_visibility(self):
        rng = np.random.default_rng(23)
        for dtype in (np.float32, np.float64):
            origin = np.array([1.12, 1.5, 1.2], np.float32)
            free = rng.random((15, 17, 14)) > 0.23
            offsets = rng.uniform(-2, 2, size=(400, 3)).astype(dtype)
            size = np.array([0.19, 0.2, 0.18])
            bb = np.array([0.05, -0.1, 0.22])
            start = tuple(np.floor((origin - bb) / size).astype(int))
            ts = np.linspace(0, 1, 45, endpoint=False)[1:]
            target = np.floor(((origin + offsets) - bb) / size).astype(int)
            ids = np.floor((origin + offsets[:, None] * ts[None, :, None] - bb) / size).astype(int)
            inside = ((ids >= 0) & (ids < free.shape)).all(2)
            vis = free[tuple(np.clip(ids, 0, np.asarray(free.shape) - 1).transpose(2, 0, 1))]
            vis |= (ids == target[:, None]).all(2) | (ids == start).all(2)
            expected = (inside & vis).all(1)
            self.assertTrue(expected.any() and not expected.all())
            np.testing.assert_array_equal(
                clear_rays(origin, offsets, target, ts, bb, size, start, free), expected
            )

    def test_lazy_survey(self):
        a, b = {}, {}
        called = []
        for t in range(1, 100):

            def survey():
                called.append(t)
                return dict(best_value=0.2, all_current_regions_considered=True)

            values = (
                t,
                100 + max(0, t - 50) * 10,
                200,
            )
            p, _ = advance(a, *values, dict(best_value=0.2, all_current_regions_considered=True), {})
            q, _ = advance(b, *values, survey, {})
            self.assertEqual(p, q)
        self.assertTrue(0 < len(called) < 20)
        self.assertEqual(a["switches"], b["switches"])

    def test_shortcut_and_obstacle(self):
        start = pose_matrix([0.5, 0.5, 0.5], 0, 0)
        end = pose_matrix([2.5, 2.5, 0.5], 90, 0)
        path = linear_motion(start, end, [[0.5, 2.5, 0.5], end[:3, 3]])
        for blocked in (set(), {(1, 1, 0)}):

            def safe(x, y):
                return blocked.isdisjoint(segment_cells(x, y, np.zeros(3), np.ones(3)))

            def feasible(pp):
                xyz = np.vstack([start[:3, 3], pp[:, :3, 3]])
                return all(safe(x, y) for x, y in zip(xyz, xyz[1:]))

            new = shorten(start, path, safe, feasible, linear_motion)
            np.testing.assert_array_equal(new[-1], end)
            self.assertTrue(feasible(new))
            length = samples(start[:3, 3], new)[2]
            self.assertLessEqual(length, 4.00001)
            if not blocked:
                self.assertAlmostEqual(length, np.sqrt(8), places=5)
            else:
                self.assertGreater(length, np.sqrt(8) + 0.05)

    def test_revisit_cost(self):
        hist = RouteHistory(500)
        a = pose_matrix([0, 0, 0], 0, 0)
        b = pose_matrix([5, 0, 0], 0, 0)
        hist.record(a[:3, 3], b[None])
        self.assertEqual(hist.penalty(100, b[:3, 3], a[None], 0, "search"), 0)
        self.assertEqual(hist.penalty(490, b[:3, 3], a[None], 0, "travel"), 0)
        new = pose_matrix([10, 0, 0], 0, 0)
        old = hist.penalty(490, b[:3, 3], a[None], 0, "search")
        self.assertGreater(old, hist.penalty(490, b[:3, 3], new[None], 0, "search"))


class CoverageAnalysis(unittest.TestCase):
    def test_opposite_direction_and_stationary_motion(self):
        route = np.array([[0, 0, 0], [5, 0, 0], [5, 0, 0], [0, 0, 0]], dtype=float)
        self.assertEqual(distances(route[1:3])["path_m"], 0)
        self.assertEqual(distances(route[:3])["repeated_m"], 0)
        self.assertGreater(distances(route)["reverse_m"], 3.9)
        overpass = route.copy()
        overpass[2:, 2] = 1
        self.assertEqual(distances(overpass)["reverse_m"], 0)

    def test_measured_thresholds(self):
        xyz = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]], dtype=float)
        rows = [
            dict(
                O=i,
                U=10 * i,
                path_m=i - 1,
                wall_seconds=1.2 * i,
                scene="room",
                seed=23,
                mode="guided",
                reference_sha256="abc",
                cov10_pct=cov,
            )
            for i, cov in enumerate([77, 95.1, 94.7], 1)
        ]
        result = by_coverage(xyz, [0, 1, 2], rows[::-1], [95, 97])["first_measured"]
        self.assertEqual(result["95"]["O"], 2)
        self.assertIsNone(result["97"])
        merged = by_coverage(xyz, [0, 1, 2], rows, [80, 90, 95])["intervals"]
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["target_to"], 95)
        self.assertAlmostEqual(merged[0]["meters_per_point"], 1 / 95.1)
        rows[1]["path_m"] = 1.5
        with self.assertRaises(ValueError):
            by_coverage(xyz, [0, 1, 2], rows, [95])


if __name__ == "__main__":
    unittest.main()
