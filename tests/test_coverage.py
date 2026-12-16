"""CPU checks for offline geometry, capture timing and provenance."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))
from build_reference import backproject, unique_cells
from coverage_series import series
from coverage_video import captions, reading
from metrics import surface_metrics
from replay import schedule


class Coverage(unittest.TestCase):
    def setUp(self):
        self.rows = [
            dict(
                scene="hm3d/example",
                mode="room-route",
                seed=23,
                reference_sha256="ref",
                registration_sha256="split",
                model_sha256=str(n),
                O=n,
                cov10_pct=c,
            )
            for n, c in [(25, 45.2), (50, 97.1), (75, 96.8)]
        ]
        self.meta = dict(
            scene="hm3d/example",
            clean=True,
            views=75,
            fps=30,
            seconds=5,
            frames=180,
            panels=[
                dict(
                    mode="room-route",
                    seed=23,
                    model_sha256="75",
                    model_hashes={"O0025": "25", "O0050": "50", "O0075": "75"},
                )
            ],
            anchors=[25, 50, 75],
            anchor_frames={"O0025": 48, "O0050": 99, "O0075": 149},
        )

    def test_geometry_threshold_and_sampling(self):
        points = np.array([[0.0, 0, 0]])
        result = surface_metrics(points, np.array([[0.099, 0, 0], [0.101, 0, 0]]))
        self.assertEqual(result["cov10_pct"], 50)
        self.assertEqual(result["cov5_pct"], 0)
        p = np.array([[0.01, 0, 0], [0.02, 0, 0], [-0.01, 0, 0]])
        np.testing.assert_allclose(sorted(unique_cells(p)[:, 0]), [-0.01, 0.01])

    def test_projection_keeps_positive_unclipped_depth(self):
        k = np.array([[1, 0, 0.5], [0, 1, 0.5], [0, 0, 1]])
        depth = np.zeros((8, 8))
        depth[0, 0], depth[0, 4], depth[4, 4] = 7, np.nan, -1
        pose = dict(x=0, y=0, z=1.5, yaw=0)
        surface = backproject([pose], lambda _: depth, k, depth.shape)
        self.assertEqual(surface.shape, (1, 3))
        np.testing.assert_allclose(surface[0], [7, 3.0625, 4.5625])

    def test_hold_until_measured_and_keep_decreases(self):
        values = captions(self.meta, series(self.rows))
        self.assertTrue(all(v is None for v in values[:48]))
        self.assertIsNone(values[48]["delta_pp"])
        self.assertEqual(values[98]["O"], 25)
        self.assertEqual(values[99]["O"], 50)
        self.assertEqual(values[148]["O"], 50)
        self.assertAlmostEqual(values[149]["delta_pp"], -0.3)
        self.assertEqual(values[149], values[-1])
        for frame, (at, _) in enumerate(schedule(75, 150, 30)):
            n = int(at + 1e-9) + 1
            self.assertEqual(values[frame]["O"] if values[frame] else 0, n // 25 * 25)

    def test_mixed_references_and_planners(self):
        for field in ("scene", "mode", "seed", "reference_sha256", "registration_sha256"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                series([self.rows[0], dict(self.rows[1], **{field: "wrong"})])

    def test_overlay_contains_only_an_optional_corner_measurement(self):
        for width in (960, 1440):
            self.assertTrue(np.all(reading(width) == 255))
            for delta in (None, -0.004, 0.31):
                bar = reading(width, 92.01, delta)
                self.assertTrue(np.all(bar[:, : width // 2] == 255))
                self.assertTrue(np.any(bar[:, width // 2 :] < 200))

    def test_invalid_readings(self):
        for val in [-1, 101, np.nan]:
            with self.assertRaises(ValueError):
                series([dict(self.rows[0], cov10_pct=val)])
        with self.assertRaises(ValueError):
            series(self.rows[::-1])
        data = series(self.rows)
        data["measurements"][-1]["delta_pp"] = 0
        with self.assertRaises(ValueError):
            captions(self.meta, data)

    def test_mismatched_video_or_model(self):
        for change in (dict(clean=False), dict(scene="hssd/example"), dict(anchors=[25, 75])):
            with self.assertRaises(ValueError):
                captions(dict(self.meta, **change), series(self.rows))
        for idx in [0, -1]:
            rows = deepcopy(self.rows)
            rows[idx]["model_sha256"] = "unrelated"
            with self.assertRaises(ValueError):
                captions(self.meta, series(rows))
        meta = deepcopy(self.meta)
        meta["anchor_frames"]["O0025"] -= 1
        with self.assertRaises(ValueError):
            captions(meta, series(self.rows))
