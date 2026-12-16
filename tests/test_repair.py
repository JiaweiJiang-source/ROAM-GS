"""Contract tests for patch inspection and offline reprojection."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / name) for name in ("roamgs", "tools", "native/ActiveGS", "evaluation")]
from uav_planner import pose_matrix
from repair import Inspection
from route_cost import RouteHistory
from repair_quality import Cells, rays, targets


def pose(x=0, yaw=0, pitch=0):
    return pose_matrix([x, 0, 0], yaw, pitch)


class PatchViews(unittest.TestCase):
    def test_recent_similarity_and_new_orientation(self):
        f = Inspection([pose()])
        np.testing.assert_array_equal(
            f.fresh([pose(), pose(0.3, 20), pose(0, 60), pose(0, 0, 60), pose(0.6)]),
            [False, False, True, True, True],
        )
        self.assertEqual(f.fresh([]).size, 0)

    def test_old_pose_and_familiar_corridor(self):
        history = Inspection([pose()] + [pose(7)] * 40)
        np.testing.assert_array_equal(history.fresh([pose(), pose(0.32, 25)]), [False, True])
        old, new = [{"path": np.array([p])} for p in (pose(), pose(1))]
        self.assertIs(history.admissible([old, new])[0], new)
        self.assertIs(history.admissible([old])[0], old)

    def test_candidate_locations_and_pitch(self):
        pos = np.array([0.0, 0.0, 0.0])
        loc = np.array([[0.0, 0.0, 0.0], [0.0, 0.62, 0.0], [0.0, -0.62, 0.0], [0.0, 0.0, 0.55]])
        i = Inspection([pose(0, 90)])

        def views(x):
            return i.nearby(
                {"center": np.array([x, 0.0, 0.0])}, pos, loc, cKDTree(loc), pose_matrix, (-60, 0, 60)
            )

        candidates = views(1.5)
        self.assertGreaterEqual(len(candidates), 3)
        self.assertFalse(views(9.0))
        for p in candidates:
            self.assertTrue(np.any(np.all(np.isclose(p[:3, 3], loc), axis=1)))
            self.assertIn(round(np.rad2deg(np.arcsin(p[2, 2]))), (-60, 0, 60))

    def test_commitment_and_opening(self):
        f = Inspection([pose(-1), pose()])
        h = RouteHistory(300)
        h.record(pose(-3)[:3, 3], pose()[None])

        def penalty(x, mode="search", opening=0.0):
            goal = pose(x)
            candidate = dict(
                goal=goal, path=goal[None], full_route_m=abs(x), region_meta=dict(region_kind="quality")
            )
            return f.repair_cost(candidate, "refine", dict(mode=mode), h, lambda p: opening)

        self.assertGreater(penalty(-2), penalty(2))
        self.assertGreater(penalty(-2), penalty(-2, opening=0.5))
        self.assertEqual(penalty(-2, mode="travel"), 0.0)
        self.assertTrue(np.isfinite(penalty(0.0)))


class OfflineTargets(unittest.TestCase):
    def test_backproject_stride_negative_depth_and_origin(self):
        k = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]])
        r = rays(k, (1, 4), 1)
        np.testing.assert_allclose(r[:, ::2], rays(k, (1, 4), 2))
        cells = Cells([(-1, 0, 1), (0, 0, 1), (0, 0, 2)])
        ids, labels = cells.lookup(r, np.array([[1.0, 1.0, -2.0, np.nan]]), np.eye(4))
        np.testing.assert_array_equal(ids, [0, 1])
        np.testing.assert_array_equal(labels, [0, 1])
        shifted = np.eye(4)
        shifted[1, 3] = -2
        self.assertEqual(cells.lookup(r, np.ones((1, 4)), shifted)[0].size, 0)

    def test_use_failed_attempts_too(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = Path(tmp)
            cp = r / "checkpoints" / "O0004"
            cp.mkdir(parents=True)
            d = r / "uav_decisions"
            d.mkdir()
            rows = [{}]
            for n, attempt, pixels in [(2, True, 1200), (3, False, 1900), (4, True, 12)]:
                rows.append(
                    dict(
                        repair_feedback=dict(
                            quality_gain=False,
                            decision_step=n - 1,
                            observed_step=n,
                            region_id=-2,
                            observation_attempt=attempt,
                            pixel_count=pixels,
                        )
                    )
                )
            (cp / "TIMELINE.json").write_text(json.dumps(rows))
            (d / "0001.json").write_text(
                json.dumps(dict(step=1, selected_region_id=-2, repair_patch="-1,0,4"))
            )
            self.assertEqual(targets(r, 1, 4), {(-1, 0, 4): 1})
            with self.assertRaises(ValueError):
                targets(r, 2, 4)
