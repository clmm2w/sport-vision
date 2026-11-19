"""逐动作核对、异常骨架与共同截止回归；不读取私人录像。"""

import unittest
from unittest.mock import patch

from sport_vision.application.situp_validation import (
    CountEvent,
    ReplaySample,
    check_cycles,
    replay_samples,
)
from sport_vision.exercises.tracking import PoseContinuityFilter
from tests.helpers.poses import core


class CycleValidationTests(unittest.TestCase):
    def test_matching_total_cannot_hide_one_miss_plus_one_duplicate(self):
        events = [CountEvent(1.2, 1.2, 1), CountEvent(1.4, 1.4, 2)]
        result = check_cycles(events, [[1, 2], [2, 3]], 2)
        self.assertFalse(result["passed"])
        self.assertEqual(result["missing_cycles"], [2])
        self.assertEqual(result["repeated_cycles"], [1])

    def test_every_label_needs_one_count_and_rest_never_adds_counts(self):
        events = [CountEvent(1.2, 1.2, 1), CountEvent(2.4, 2.4, 2)]
        self.assertTrue(check_cycles(events, [[1, 2], [2, 3]], 2)["passed"])
        events.append(CountEvent(4, 4, 3))
        self.assertEqual(check_cycles(events, [[1, 2], [2, 3]], 3)["outside_cycles"], [4])

    def test_label_windows_cannot_overlap_or_contain_nonfinite_times(self):
        for windows in ([[1, 3], [2, 4]], [[0, float("nan")]], [[2, 1]]):
            with self.subTest(windows=windows), self.assertRaises(ValueError):
                check_cycles([], windows, 0)

    @patch("sport_vision.exercises.situp_basic.MOTION_STANDARDS_ENABLED", True)
    def test_replay_keeps_65ms_low_and_never_counts_after_shared_deadline(self):
        samples = [
            ReplaySample(at, at + 0.02, at, [core(up=up)])
            for at, up in (
                (0.1, False),
                (1, False),
                (1.065, False),
                (1.1, True),
                (1.13, True),
                (1.2, False),
                (1.265, False),
                (60.98, True),
                (61.02, True),
            )
        ]
        count, events = replay_samples(samples, 1)
        self.assertEqual(count, 1)
        self.assertEqual([event.count for event in events], [1])


class PoseQualityTests(unittest.TestCase):
    def test_one_hip_jump_is_rejected_without_poisoning_next_valid_frame(self):
        quality = PoseContinuityFilter()
        quality.reset(core(), 0, 60)
        self.assertFalse(quality.accept(core(shift=100), 0.02))
        self.assertTrue(quality.accept(core(up=True), 0.04))

    def test_torso_rotation_is_allowed_and_long_gap_expires_velocity_reference(self):
        quality = PoseContinuityFilter()
        quality.reset(core(), 0, 60)
        self.assertTrue(quality.accept(core(up=True), 0.02))
        self.assertTrue(quality.accept(core(shift=100), 0.5))
