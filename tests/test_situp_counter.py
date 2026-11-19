"""Regression tests for poses which the old angle/proximity check counted."""

import unittest
from tests.helpers.poses import pose, both_sides, transform

from sport_vision.exercises.situp_counter import MIN_TORSO_PIXELS, SitUpCounter


class SitUpCounterTests(unittest.TestCase):
    def test_valid_cycle_accepts_reaching_past_knee_and_requires_fresh_bottom(self):
        counter = SitUpCounter()
        past_knee = pose(up=True, elbow=(180, 108, 1))
        for index, frame in enumerate([pose(up=True), pose(), pose()] + [past_knee] * 5):
            counter.update(frame, index * 80)
        self.assertEqual(counter.count, 1)

    def test_rejects_short_and_invalid_cycles(self):
        bottom, top = pose(), pose(up=True)
        cases = {
            "shallow bottom": (pose(shoulder=(50, 133, 1)), top),
            "elbow short of knee": (bottom, pose(up=True, elbow=(124, 109, 1))),
            "hand leaves head then returns": (bottom, pose(up=True, wrist=(145, 125, 1)), top),
            "knees straighten": (bottom, pose(up=True, knee=(150, 140, 1)), top),
            "ankles move": (bottom, pose(up=True, ankle=(210, 128, 1)), top),
            "hips lift": (bottom, pose(up=True, hip=(110, 133, 1)), top),
            "visible second elbow short of knee": (
                both_sides(bottom, pose(other_side=True)),
                both_sides(top, pose(up=True, other_side=True, elbow=(124, 109, 1))),
            ),
        }
        for label, frames in cases.items():
            with self.subTest(label=label):
                counter = SitUpCounter()
                for index, frame in enumerate(frames):
                    counter.update(frame, index * 160)
                    counter.update(frame, index * 160 + 80)
                self.assertEqual(counter.count, 0)

    def test_loss_or_side_switch_discards_partial_cycle_and_allows_recovery(self):
        for interruption in (
            None,
            pose(up=True, wrist=(120, 83, 0.1)),
            pose(up=True, other_side=True),
        ):
            with self.subTest(interruption=interruption):
                counter = SitUpCounter()
                counter.arm_confirmed_down(pose())
                self.assertEqual(counter.update(pose(up=True), 80).phase, "正在确认坐起")
                self.assertEqual(counter.update(interruption, 160).phase, "关键点不足，跟踪丢失")
                for ts in (240, 320):
                    counter.update(pose(up=True), ts)
                self.assertEqual(counter.count, 0)
                for ts, frame in zip(
                    (400, 480, 560, 640), (pose(), pose(), pose(up=True), pose(up=True))
                ):
                    counter.update(frame, ts)
                self.assertEqual(counter.count, 1)

    def test_readiness_distinguishes_invalid_form_from_missing_points(self):
        counter = SitUpCounter()
        hands_away = pose(wrist=(90, 110, 1))
        self.assertTrue(counter.has_measurement(hands_away))
        self.assertFalse(counter.can_start(hands_away))
        wrist_hidden = pose(wrist=(90, 110, 0))
        self.assertFalse(counter.has_measurement(wrist_hidden))
        self.assertFalse(counter.can_start(wrist_hidden))
        self.assertTrue(counter.can_start(pose()))

    def test_valid_cycles_are_invariant_to_size_and_horizontal_mirroring(self):
        for scale in (0.5, 1, 2):
            for mirror in (False, True):
                with self.subTest(scale=scale, mirror=mirror):
                    counter = SitUpCounter()
                    bottom = transform(pose(), scale=scale, mirror=mirror)
                    top = transform(pose(up=True), scale=scale, mirror=mirror)
                    for timestamp, frame in zip((0, 80, 160, 240), (bottom, bottom, top, top)):
                        counter.update(frame, timestamp)
                    self.assertEqual(counter.count, 1)

    def test_visible_other_side_must_meet_angle_and_movement_checks(self):
        bottom = both_sides(pose(), pose(other_side=True))
        cases = {
            "opposing torso angles": {"shoulder": (50, 150, 1)},
            "other ankle moves": {"ankle": (210, 128, 1)},
            "other hip lifts": {"hip": (110, 133, 1)},
        }
        for label, changes in cases.items():
            with self.subTest(label=label):
                counter = SitUpCounter()
                top = both_sides(pose(up=True), pose(up=True, other_side=True, **changes))
                for timestamp, frame in zip((0, 80, 160, 240), (bottom, bottom, top, top)):
                    counter.update(frame, timestamp)
                self.assertEqual(counter.count, 0)

    def test_each_side_uses_its_own_bottom_scale(self):
        bottom = both_sides(pose(), transform(pose(other_side=True), scale=0.5))
        for label, changes, expected in (
            ("valid", {}, 1),
            ("elbow short on smaller side", {"elbow": (130, 110, 1)}, 0),
            ("ankle moves on smaller side", {"ankle": (210, 150, 1)}, 0),
        ):
            with self.subTest(label=label):
                counter = SitUpCounter()
                top = both_sides(
                    pose(up=True), transform(pose(up=True, other_side=True, **changes), scale=0.5)
                )
                for timestamp, frame in zip((0, 80, 160, 240), (bottom, bottom, top, top)):
                    counter.update(frame, timestamp)
                self.assertEqual(counter.count, expected)

    def test_newly_visible_side_requires_its_own_bottom(self):
        counter = SitUpCounter()
        counter.arm_confirmed_down(pose())
        top = both_sides(pose(up=True), pose(up=True, other_side=True))
        first = counter.update(top, 80)
        self.assertEqual(first.issue, "观测侧发生变化")
        counter.update(top, 160)
        self.assertEqual(counter.count, 0)
        bottom = both_sides(pose(), pose(other_side=True))
        for timestamp, frame in zip((240, 320, 400, 480), (bottom, bottom, top, top)):
            counter.update(frame, timestamp)
        self.assertEqual(counter.count, 1)

    def test_frame_gap_boundary_and_recovery(self):
        for interval, expected in ((250, 1), (251, 0)):
            with self.subTest(interval=interval):
                counter = SitUpCounter()
                counter.arm_confirmed_down(pose())
                counter.update(pose(up=True), 0)
                result = counter.update(pose(up=True), interval)
                self.assertEqual(result.count, expected)
                self.assertEqual(result.issue, "画面间隔过长" if interval > 250 else "")
                for timestamp, frame in zip(
                    (interval + 80, interval + 160, interval + 240, interval + 320),
                    (pose(), pose(), pose(up=True), pose(up=True)),
                ):
                    counter.update(frame, timestamp)
                self.assertEqual(counter.count, expected + 1)

    def test_frame_gap_preserves_current_frame_for_fresh_bottom_confirmation(self):
        counter = SitUpCounter()
        counter.update(pose(), 0)
        result = counter.update(pose(), 251)
        self.assertEqual(result.issue, "画面间隔过长")
        self.assertEqual(result.phase, "正在确认躺稳")
        self.assertEqual(counter.update(pose(), 331).phase, "已就位，请坐起")

    def test_tracking_loss_is_reported_as_a_structured_issue(self):
        result = SitUpCounter().update(None, 0)
        self.assertEqual(result.issue, "关键点不足，跟踪丢失")

    def test_new_side_restarts_bottom_confirmation_before_a_baseline_exists(self):
        counter = SitUpCounter()
        self.assertEqual(counter.update(pose(), 0).phase, "正在确认躺稳")
        bottom = both_sides(pose(), pose(other_side=True))
        self.assertEqual(counter.update(bottom, 80).phase, "正在确认躺稳")
        self.assertEqual(counter.update(bottom, 144).phase, "正在确认躺稳")
        self.assertEqual(counter.update(bottom, 145).phase, "已就位，请坐起")
        top = both_sides(pose(up=True), pose(up=True, other_side=True))
        counter.update(top, 200)
        self.assertEqual(counter.update(top, 265).count, 1)

    def test_newly_required_side_restarts_top_confirmation(self):
        counter = SitUpCounter()
        counter.arm_confirmed_down(both_sides(pose(), pose(other_side=True)))
        self.assertEqual(counter.update(pose(up=True), 0).phase, "正在确认坐起")
        top = both_sides(pose(up=True), pose(up=True, other_side=True))
        self.assertEqual(counter.update(top, 80).count, 0)
        self.assertEqual(counter.update(top, 144).count, 0)
        self.assertEqual(counter.update(top, 145).count, 1)

    def test_tiny_subject_is_rejected_and_clear_measurements_can_recover(self):
        counter = SitUpCounter()
        tiny = transform(pose(), scale=0.025)
        self.assertFalse(counter.has_measurement(tiny))
        self.assertFalse(counter.can_start(tiny))
        self.assertEqual(counter.measurement_issue(tiny), "人体在画面中过小")
        with self.assertRaises(ValueError):
            counter.arm_confirmed_down(tiny)
        counter.arm_confirmed_down(pose())
        counter.update(pose(up=True), 0)
        result = counter.update(transform(pose(up=True), scale=0.025), 80)
        self.assertEqual((result.count, result.issue), (0, "人体在画面中过小"))
        for timestamp in (160, 240):
            self.assertEqual(counter.update(pose(up=True), timestamp).count, 0)
        for timestamp, frame in zip(
            (320, 400, 480, 560), (pose(), pose(), pose(up=True), pose(up=True))
        ):
            counter.update(frame, timestamp)
        self.assertEqual(counter.count, 1)

    def test_minimum_torso_size_boundary_and_visible_other_side(self):
        counter = SitUpCounter()
        self.assertTrue(counter.can_start(transform(pose(), scale=MIN_TORSO_PIXELS / 60)))
        self.assertFalse(counter.can_start(transform(pose(), scale=(MIN_TORSO_PIXELS - 0.1) / 60)))
        mixed = both_sides(pose(), transform(pose(other_side=True), scale=0.1))
        self.assertFalse(counter.can_start(mixed))
        self.assertEqual(counter.update(mixed, 0).issue, "人体在画面中过小")
