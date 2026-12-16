"""Room-level checks on only accepted surface evidence and pre-checked paths."""

import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / name) for name in ("roamgs", "tools", "evaluation")]
from uav_planner import pose_matrix
from room import RoomCheck, RoomInspection
from room_replay import sweep


def view(x, z=1.5):
    return pose_matrix([x, 0.0, z], 0, 0)


class RoomTests(unittest.TestCase):
    def setUp(self):
        self.check = RoomCheck()
        self.check.points = np.array([[2.0, 0, 1.5]])
        self.k = np.array([[0.9, 0, 0.5], [0, 0.9, 0.5], [0, 0, 1.0]])

    def decide(self, step=25, opening=0, locked=False, stagnant=False, need=0.19, gap=0.39):
        pool = [dict(goal=view(x), path=view(x)[None], full_route_m=x) for x in (2.0, 0.4, 0.1)]
        # A third, ineligible view must never affect a decision.
        scores = [gap, 0.0, 20.0]
        with patch.object(self.check, "support", side_effect=[(0.20, 0.01), (0.4, need)]) as support:
            record = self.check.rank(
                pool,
                [0, 1],
                scores,
                view(0)[:3, 3],
                1.5,
                step,
                locked,
                lambda p: opening if p[0, 3] > 1 else 0.0,
                None,
                self.k,
                stagnant,
            )
        if locked:
            support.assert_not_called()
        self.assertEqual(scores[2], 20)
        json.dumps(record, allow_nan=False)
        return record, int(np.argmax(scores[:2]))

    def test_predeparture_and_cooldown(self):
        event, selected = self.decide()
        self.assertEqual((event["held"], event["proposed"], selected), (True, 0, 1))
        self.assertEqual(self.decide(31)[0]["reason"], "cooldown")
        self.assertTrue(self.decide(32)[0]["held"])

    def test_skip_locked_and_promising_opening(self):
        for kwargs in [dict(locked=True), dict(opening=0.3), dict(opening=0.08, stagnant=True)]:
            event, selected = self.decide(**kwargs)
            self.assertEqual((event["held"], selected), (False, 0))
        self.assertEqual(self.decide(need=0.02)[0]["reason"], "insufficient_support")
        self.assertEqual(self.decide(gap=2.0)[0]["reason"], "travel_more_useful")

    def test_empty_hidden_and_stale_support(self):
        def visible(p, points):
            return np.ones(len(points), dtype=bool), None

        row = dict(last_seen=6, residual=0.15, missing=0.0, dirs=[[-1.0, 0.0, 0.0]])
        self.check.prepare([((9, 0, 7), row), ((11, 0, 7), row)], 0.2, view(0)[:3, 3], 9)
        area, value = self.check.support(view(0), visible, self.k)
        self.assertGreater(value, 0.0)
        self.assertAlmostEqual(area, 1 / 64)  # same image tile
        self.assertEqual(
            self.check.support(view(0), lambda p, x: (np.zeros(len(x), bool), None), self.k), (0, 0)
        )
        self.check.prepare([((9, 0, 7), row)], 0.2, view(0)[:3, 3], 25)
        self.assertEqual(self.check.support(view(0), visible, self.k)[1], 0.0)
        self.check.prepare([], 0.2, view(0)[:3, 3], 26)
        self.assertEqual(self.check.points.shape, (0, 3))

    def test_direction_and_neighbourhood(self):
        row = dict(last_seen=7, residual=0.0, missing=0.0, dirs=[[-1.0, 0.0, 0.0]])
        items = [((9, 0, 7), row), ((80, 0, 7), row)]
        self.check.prepare(items, 0.2, view(0)[:3, 3], 7)
        self.assertEqual(len(self.check.points), 1)

        def visible(p, points):
            return np.ones(len(points), dtype=bool), None

        self.assertEqual(self.check.support(view(0), visible, self.k)[1], 0.0)
        parallax = pose_matrix([1.9, -1.5, 1.5], 90, 0)
        self.assertGreater(self.check.support(parallax, visible, self.k)[1], 0.0)

    def test_wide_proposals_stay_on_valid_samples(self):
        start, now = view(0), view(0, 0.5)
        points = np.array([[0, 0, 0.5], [0, 0.62, 1.5], [0, 0, 1.5], [0, -0.62, 1.5]])
        inspector = RoomInspection([start, now])
        views = inspector.nearby(
            dict(center=np.array([1.6, 0, 1.5])),
            now[:3, 3],
            points,
            cKDTree(points),
            pose_matrix,
            (-60, 0, 60),
        )
        self.assertTrue(any(abs(v[2, 3] - 1.5) < 0.01 and v[2, 2] == 0 for v in views))
        for pose in views:
            self.assertLess(np.linalg.norm(points - pose[:3, 3], axis=1).min(), 1e-5)

    def test_registered_camera_in_sweep(self):
        offset = sweep(22, 135)
        self.assertEqual((offset[0], offset[-1]), (22, -22))
        self.assertTrue(np.all(np.diff(offset) <= 0))
        self.assertGreater(np.count_nonzero(offset == 0), 1)
        np.testing.assert_allclose(offset, -offset[::-1], atol=1e-10)
        with self.assertRaises(ValueError):
            sweep(181, 43)


class RouteCostTests(unittest.TestCase):
    def price(self, mode="search", opening=0.0, region="quality", eligible=(0, 1)):
        from room import price_return
        from route_cost import RouteHistory

        history = RouteHistory(300)
        history.record(view(3.0)[:3, 3], view(0)[None])
        pool = [
            dict(
                goal=view(x),
                path=view(first)[None],
                checked_route=np.stack((view(first), view(x))),
                full_route_m=abs(x),
                remaining_route_m=abs(x - first),
                region_meta=dict(region_kind=region),
            )
            for x, first in [(3.0, 0.5), (-0.75, -0.75)]
        ]
        scores = [0.5, 0.3]
        note = price_return(
            pool, eligible, scores, view(0)[:3, 3], history, dict(mode=mode), lambda p: opening
        )
        return scores, note

    def test_suffix_can_change_choice(self):
        scores, note = self.price()
        self.assertEqual((note["before"], note["after"]), (0, 1))
        self.assertGreater(scores[1], scores[0])
        self.assertEqual(note["after_cost"], 0)

    def test_respect_travel_openings_and_frontiers(self):
        for kwargs in (
            dict(mode="travel"),
            dict(opening=0.2),
            dict(region="frontier"),
            dict(eligible=[0]),
        ):
            scores, _ = self.price(**kwargs)
            self.assertEqual(scores, [0.5, 0.3])


if __name__ == "__main__":
    unittest.main()
