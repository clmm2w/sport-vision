"""Review motion evidence must never be presented as a certified sit-up score."""

import math
import unittest

from sport_vision.exercises.situp_review import REVIEW_ISSUE, ReviewMotionCounter
from tests.helpers.poses import both_sides, pose, transform


def angled(angle, *, other_side=False, visibility=1):
    radians = math.radians(angle)
    return pose(
        other_side=other_side,
        shoulder=(110 - 60 * math.cos(radians), 150 - 60 * math.sin(radians), visibility),
    )


class ReviewMotionCounterTests(unittest.TestCase):
    def test_hidden_hands_and_elbows_still_observe_one_motion_for_review(self):
        counter = ReviewMotionCounter()
        bottom = pose(wrist=(39, 144, 0), elbow=(36, 110, 0), ear=(34, 145, 0))
        top = pose(up=True, wrist=(120, 83, 0), elbow=(148, 109, 0), ear=(119, 80, 0))
        self.assertTrue(counter.has_measurement(bottom))
        self.assertTrue(counter.can_start(bottom))
        armed = counter.arm_confirmed_down(bottom)
        self.assertEqual(armed.issue, REVIEW_ISSUE)
        counter.update(top, 0)
        result = counter.update(top, 65)
        self.assertEqual(result.count, 1)
        self.assertEqual(result.elbow_knee_ratio, None)
        self.assertEqual(result.issue, REVIEW_ISSUE)
        self.assertIn("已记录动作", result.phase)
        self.assertEqual(counter.mode, "needs_review")
        self.assertTrue(counter.is_review)

    def test_readiness_uses_only_a_complete_core_side_and_ignores_far_jitter(self):
        counter = ReviewMotionCounter()
        far = pose(other_side=True, shoulder=(80, 40, 0.99), ankle=(190, 150, 0))
        frame = both_sides(pose(), far)
        self.assertEqual(counter.observed_sides(frame), frozenset({0}))
        self.assertTrue(counter.can_start(frame))
        other_best = both_sides(angled(0, visibility=0.7), pose(other_side=True))
        self.assertEqual(counter.observed_sides(other_best), frozenset({1}))
        self.assertTrue(counter.can_start(other_best))

    def test_sitting_standing_and_straight_knees_do_not_start_or_count(self):
        invalid = (pose(up=True), angled(90), pose(knee=(150, 140, 1)))
        for frame in invalid:
            with self.subTest(frame=frame):
                counter = ReviewMotionCounter()
                self.assertFalse(counter.can_start(frame))
                self.assertTrue(counter.readiness_issue(frame))
                with self.assertRaises(ValueError):
                    counter.arm_confirmed_down(frame)
                for ts in (0, 80, 160):
                    counter.update(frame, ts)
                self.assertEqual(counter.count, 0)

    def test_up_requires_absolute_angle_and_rise_from_preparation_reference(self):
        for low_angle, high_angle in ((0, 49), (25, 59), (30, 64)):
            with self.subTest(low=low_angle, high=high_angle):
                counter = ReviewMotionCounter()
                counter.arm_confirmed_down(angled(low_angle))
                for ts in (0, 65, 130):
                    counter.update(angled(high_angle), ts)
                self.assertEqual(counter.count, 0)
        counter = ReviewMotionCounter()
        counter.arm_confirmed_down(angled(25))
        counter.update(angled(60), 0)
        self.assertEqual(counter.update(angled(60), 65).count, 1)

    def test_hold_boundaries_and_repeated_high_frames_never_duplicate_motion(self):
        counter = ReviewMotionCounter()
        counter.arm_confirmed_down(pose())
        counter.update(pose(up=True), 0)
        self.assertEqual(counter.update(pose(up=True), 64).count, 0)
        self.assertEqual(counter.update(pose(up=True), 65).count, 1)
        for ts in (130, 195, 260):
            self.assertEqual(counter.update(pose(up=True), ts).count, 1)
        counter.update(pose(), 325)
        counter.update(pose(), 389)
        counter.update(pose(up=True), 390)
        self.assertEqual(counter.update(pose(up=True), 455).count, 1)
        for ts, frame in ((520, pose()), (585, pose()), (650, pose(up=True)), (715, pose(up=True))):
            counter.update(frame, ts)
        self.assertEqual(counter.count, 2)

    def test_down_must_return_to_low_reference_before_another_rise(self):
        counter = ReviewMotionCounter()
        counter.arm_confirmed_down(angled(0))
        for ts, angle in ((0, 70), (65, 70), (130, 25), (195, 25), (260, 70), (325, 70)):
            counter.update(angled(angle), ts)
        self.assertEqual(counter.count, 1)
        for ts, angle in ((390, 5), (455, 5), (520, 70), (585, 70)):
            counter.update(angled(angle), ts)
        self.assertEqual(counter.count, 2)

    def test_real_lower_posture_refreshes_reference_for_later_motion(self):
        counter = ReviewMotionCounter()
        counter.arm_confirmed_down(angled(25))
        for ts, angle in ((0, 60), (65, 60), (130, 0), (195, 0), (260, 50), (325, 50)):
            counter.update(angled(angle), ts)
        self.assertEqual(counter.count, 2)

    def test_joint_loss_and_side_switch_discard_pending_motion(self):
        interruptions = (None, pose(up=True, knee=(150, 110, 0.49)), pose(up=True, other_side=True))
        for interruption in interruptions:
            with self.subTest(interruption=interruption):
                counter = ReviewMotionCounter()
                counter.arm_confirmed_down(pose())
                counter.update(pose(up=True), 0)
                result = counter.update(interruption, 65)
                self.assertEqual(result.count, 0)
                for ts in (130, 195):
                    counter.update(pose(up=True), ts)
                self.assertEqual(counter.count, 0)
                for ts, frame in (
                    (260, pose()),
                    (325, pose()),
                    (390, pose(up=True)),
                    (455, pose(up=True)),
                ):
                    counter.update(frame, ts)
                self.assertEqual(counter.count, 1)

    def test_side_stays_locked_when_far_chain_becomes_more_visible(self):
        counter = ReviewMotionCounter()
        counter.arm_confirmed_down(angled(0, visibility=0.7))
        top = both_sides(angled(70, visibility=0.7), angled(0, other_side=True))
        self.assertEqual(counter.observed_sides(top), frozenset({0}))
        counter.update(top, 0)
        self.assertEqual(counter.update(top, 65).count, 1)

    def test_long_gap_requires_fresh_low_posture(self):
        for gap, expected in ((250, 1), (251, 0)):
            with self.subTest(gap=gap):
                counter = ReviewMotionCounter()
                counter.arm_confirmed_down(pose())
                counter.update(pose(up=True), 0)
                result = counter.update(pose(up=True), gap)
                self.assertEqual(result.count, expected)
                if gap > 250:
                    self.assertIn("画面间隔过长", result.issue)
                    counter.update(pose(up=True), gap + 65)
                    self.assertEqual(counter.count, 0)
                    for ts, frame in (
                        (gap + 130, pose()),
                        (gap + 195, pose()),
                        (gap + 260, pose(up=True)),
                        (gap + 325, pose(up=True)),
                    ):
                        counter.update(frame, ts)
                    self.assertEqual(counter.count, 1)

    def test_baseline_ankle_and_hip_movement_discards_motion(self):
        changes = (
            {"ankle": (210, 128, 1)},
            {"hip": (110, 133, 1)},
            {"hip": (140, 150, 1), "ankle": (220, 150, 1)},
        )
        for change in changes:
            with self.subTest(change=change):
                counter = ReviewMotionCounter()
                counter.arm_confirmed_down(pose())
                counter.update(pose(up=True), 0)
                counter.update(pose(up=True, **change), 65)
                for ts in (130, 195):
                    counter.update(pose(up=True), ts)
                self.assertEqual(counter.count, 0)

    def test_visibility_finite_size_and_invalid_timestamp_boundaries(self):
        counter = ReviewMotionCounter()
        self.assertTrue(counter.has_measurement(angled(0, visibility=0.5)))
        for value in (0.499, float("nan"), float("inf")):
            self.assertFalse(counter.has_measurement(angled(0, visibility=value)))
        for value in (float("nan"), float("inf")):
            self.assertFalse(counter.has_measurement(pose(shoulder=(value, 150, 1))))
        tiny = transform(pose(), scale=0.1)
        self.assertFalse(counter.has_measurement(tiny))
        self.assertEqual(counter.measurement_issue(tiny), "人体在画面中过小")
        self.assertTrue(counter.has_measurement(transform(pose(), scale=1 / 3)))
        counter.update(pose(), 0)
        with self.assertRaises(ValueError):
            counter.update(pose(), 0)

    def test_observed_motion_is_invariant_to_scale_and_horizontal_mirroring(self):
        for scale in (0.5, 1, 2):
            for mirror in (False, True):
                with self.subTest(scale=scale, mirror=mirror):
                    counter = ReviewMotionCounter()
                    low = transform(angled(20), scale=scale, mirror=mirror)
                    high = transform(angled(60), scale=scale, mirror=mirror)
                    for ts, frame in ((0, low), (65, low), (130, high), (195, high)):
                        counter.update(frame, ts)
                    self.assertEqual(counter.count, 1)


if __name__ == "__main__":
    unittest.main()
