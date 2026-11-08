"""Preparation stability is stricter than running geometric identity checks."""

import unittest

from gym_tracking import TargetTracker
from situp_counter import Landmark
from test_situp_counter import pose, transform


def shifted(frame, distance):
    return [Landmark(point.x + distance, point.y, point.visibility) for point in frame]


class TargetTrackerReadinessTests(unittest.TestCase):
    def setUp(self):
        self.tracker = TargetTracker((0, 0, 500, 500), (0, 0, 500, 500))

    def test_sliding_during_preparation_never_accumulates_a_stable_second(self):
        for tenth in range(11):
            result = self.tracker.observe([shifted(pose(), 4 * tenth)], tenth / 10)
            self.assertFalse(result.ready)
        for tenth in range(11, 20):
            result = self.tracker.observe([shifted(pose(), 40)], tenth / 10)
            self.assertFalse(result.ready)
        self.assertTrue(self.tracker.observe([shifted(pose(), 40)], 2.0).ready)

    def test_small_image_jitter_still_allows_readiness(self):
        for tenth in range(11):
            result = self.tracker.observe([shifted(pose(), 2 * (tenth % 2))], tenth / 10)
        self.assertTrue(result.ready)

    def test_shoulder_motion_resets_preparation_even_with_stationary_hips(self):
        for tenth in range(11):
            frame = pose(shoulder=(50 + tenth, 150, 1))
            result = self.tracker.observe([frame], tenth / 10)
            self.assertFalse(result.ready)

    def test_preparation_threshold_does_not_restrict_running_identity(self):
        for tenth in range(11):
            self.tracker.observe([pose()], tenth / 10)
        self.assertTrue(self.tracker.lock())
        result = self.tracker.observe([shifted(pose(up=True), 10)], 1.1)
        self.assertFalse(result.retake)
        self.assertIsNotNone(result.landmarks)

    def test_invalid_form_resets_stability_and_then_recovers(self):
        for tenth in range(10):
            self.tracker.observe([pose()], tenth / 10)
        self.assertFalse(self.tracker.observe([pose(wrist=(90, 110, 1))], 1.0).ready)
        for tenth in range(11, 21):
            self.assertFalse(self.tracker.observe([pose()], tenth / 10).ready)
        self.assertTrue(self.tracker.observe([pose()], 2.1).ready)

    def test_tiny_measurements_give_a_clear_reason_and_cannot_start(self):
        for tenth in range(11):
            result = self.tracker.observe([transform(pose(), scale=0.2)], tenth / 10)
            self.assertFalse(result.ready)
            self.assertIn("Subject too small", result.reason)
        self.assertFalse(self.tracker.lock())
        for tenth in range(11, 21):
            self.assertFalse(self.tracker.observe([pose()], tenth / 10).ready)
        self.assertTrue(self.tracker.observe([pose()], 2.1).ready)


if __name__ == "__main__":
    unittest.main()
