"""校内完整周期：允许合理幅度差异，拒绝浅幅抬背与重复计数。"""

import unittest
from unittest.mock import Mock, call, patch

from sport_vision.application.situp_camera import CameraAttempt
from sport_vision.exercises.situp_basic import BasicMotionCounter
from sport_vision.exercises.situp_counter import Landmark
from sport_vision.speech.situp_speech import TestSpeech
from tests.helpers.poses import core, pose, transform


class BalancedCounterTests(unittest.TestCase):
    @staticmethod
    def forward_fold(angle=10):
        points = core(angle=angle)
        for index in (7, 11, 15):
            point = points[index]
            points[index] = Landmark(2 * points[23].x - point.x, point.y, point.visibility)
        return points

    def sequence(self, angles, *, interval=100, counter=None, start=0):
        counter = counter or BasicMotionCounter()
        results = [
            counter.update(core(angle=angle), start + index * interval)
            for index, angle in enumerate(angles)
        ]
        return counter, results

    def test_default_accepts_moderate_cycle_without_perfect_endpoints(self):
        counter, results = self.sequence([20, 35, 60, 45, 25])
        self.assertEqual([result.count for result in results], [0, 0, 0, 0, 1])
        self.assertEqual(counter.count, 1)
        self.assertTrue(counter.can_start(core(angle=30)))
        self.assertFalse(counter.can_start(core(angle=31)))

    def test_small_curls_and_upright_rocking_cannot_score(self):
        for angles in ([0, 15, 30, 15, 0] * 3, [30, 45, 32, 47, 34], [55, 70, 55] * 3):
            with self.subTest(angles=angles):
                counter, _ = self.sequence(angles)
                self.assertEqual(counter.count, 0)

    def test_rise_must_meet_both_peak_and_relative_excursion(self):
        for angles in ([0, 20, 45, 20, 0], [30, 45, 60, 45, 30]):
            counter, _ = self.sequence(angles)
            self.assertEqual(counter.count, 0)
        counter, _ = self.sequence([15, 30, 50, 30, 15])
        self.assertEqual(counter.count, 1)

    def test_peak_rebound_in_one_real_cycle_counts_once(self):
        counter, results = self.sequence([0, 20, 40, 60, 70, 59, 70, 59, 40, 20, 0])
        self.assertEqual(counter.count, 1)
        self.assertTrue(all(result.count == 0 for result in results[:-1]))

    def test_deep_forward_fold_is_not_a_return_or_a_second_repetition(self):
        for mirror in (False, True):
            with self.subTest(mirror=mirror):
                counter = BasicMotionCounter()
                frames = [
                    core(),
                    core(angle=20),
                    core(angle=60),
                    self.forward_fold(),
                    self.forward_fold(),
                    self.forward_fold(),
                    core(angle=60),
                    core(),
                ]
                for index, frame in enumerate(frames):
                    result = counter.update(transform(frame, mirror=mirror), index * 200)
                    self.assertEqual(result.count, int(index == len(frames) - 1))
                self.assertAlmostEqual(counter._motion_min_angle, 0)

    def test_forward_fold_cannot_be_the_initial_low_when_knee_direction_is_clear(self):
        for mirror in (False, True):
            counter = BasicMotionCounter()
            frame = transform(self.forward_fold(), mirror=mirror)
            self.assertFalse(counter.can_start(frame))
            self.assertEqual(counter.update(frame, 0).count, 0)
            self.assertIsNone(counter._bottom)

    def test_oblique_knee_projection_does_not_reject_normal_low(self):
        for mirror in (False, True):
            counter = BasicMotionCounter()
            for index, angle in enumerate((0, 20, 60, 20, 0)):
                frame = core(angle=angle)
                frame[25] = Landmark(106, 110, 1)
                frame = transform(frame, mirror=mirror)
                result = counter.update(frame, index * 100)
            self.assertEqual(result.count, 1)

    def test_partial_return_never_rearms_another_repetition(self):
        counter, _ = self.sequence([0, 30, 70, 55, 70, 55, 70, 30, 0])
        self.assertEqual(counter.count, 1)
        self.sequence([20, 50, 70, 30, 0], counter=counter, start=900)
        self.assertEqual(counter.count, 2)

    def test_sub_300ms_spikes_cannot_score_even_with_large_amplitude(self):
        counter, _ = self.sequence([0, 60, 0, 60, 0, 60, 0], interval=60)
        self.assertEqual(counter.count, 0)

    def test_fast_complete_300ms_cycle_still_scores(self):
        counter, _ = self.sequence([0, 20, 60, 0], interval=100)
        self.assertEqual(counter.count, 1)

    def test_brief_core_loss_preserves_peak_but_only_real_low_commits(self):
        counter, _ = self.sequence([0, 20, 60])
        self.assertEqual(counter.update(None, 250).count, 0)
        self.assertEqual(counter.update(core(angle=55), 400).count, 0)
        self.assertEqual(counter.update(core(), 500).count, 1)
        self.assertEqual(counter.update(core(), 600).count, 1)

    def test_long_core_loss_never_completes_old_peak(self):
        counter, _ = self.sequence([0, 20, 60])
        counter.update(None, 250)
        self.assertEqual(counter.update(core(), 600).count, 0)
        self.sequence([20, 60, 20, 0], counter=counter, start=700)
        self.assertEqual(counter.count, 1)

    def test_long_gap_and_side_change_require_fresh_low(self):
        for interruption in ("gap", "side"):
            with self.subTest(interruption=interruption):
                counter, _ = self.sequence([0, 20, 60])
                if interruption == "gap":
                    counter.update(core(angle=60), 1000)
                    later = 1100
                else:
                    counter.update(pose(up=True, other_side=True), 300)
                    later = 400
                self.assertEqual(counter.update(core(), later).count, 0)
                self.sequence([20, 60, 20, 0], counter=counter, start=later + 100)
                self.assertEqual(counter.count, 1)

    def test_invalid_negative_angle_cannot_poison_future_low_reference(self):
        counter, _ = self.sequence([0, -50, 60, 0, 20, 60, 20, 0])
        self.assertEqual(counter.count, 1)
        self.sequence([20, 60, 20, 0], counter=counter, start=800)
        self.assertEqual(counter.count, 2)

    def test_negative_spike_inside_low_band_cannot_move_cycle_reference(self):
        counter, _ = self.sequence([0, -25, 60, 20, 0, 20, 60, 20, 0])
        self.assertEqual(counter.count, 2)

    def test_return_tolerance_never_ratchets_low_reference_upward(self):
        counter = BasicMotionCounter()
        angles = [0]
        for _ in range(6):
            angles.extend((20, 60, 30, 12, 0))
        self.sequence(angles, counter=counter)
        self.assertEqual(counter.count, 6)
        self.assertAlmostEqual(counter._motion_min_angle, 0)

    def test_short_negative_low_burst_does_not_poison_later_complete_returns(self):
        for scale, mirror in ((1, False), (2, True)):
            counter = BasicMotionCounter()
            samples = [(0, 0), (20, -11), (40, -11), (60, -11), (80, -11)]
            samples += [(200, 20), (400, 60), (600, 3), (800, 60), (1000, 3)]
            for time, angle in samples:
                result = counter.update(
                    transform(core(angle=angle), scale=scale, mirror=mirror), time
                )
            self.assertEqual(result.count, 2)
            self.assertAlmostEqual(counter._motion_min_angle, 0)

    def test_sustained_negative_low_still_rejects_incomplete_return(self):
        counter = BasicMotionCounter()
        for time in range(0, 301, 20):
            counter.update(core(angle=0 if time == 0 else -11), time)
        self.assertAlmostEqual(counter._motion_min_angle, -11)
        counter.update(core(angle=60), 500)
        for time in (800, 900, 1000):
            self.assertEqual(counter.update(core(angle=3), time).count, 0)
        self.assertEqual(counter.update(core(angle=-11), 1100).count, 1)

    def test_separated_negative_bursts_do_not_accumulate_stability(self):
        for interruption in (None, core(angle=60)):
            counter = BasicMotionCounter()
            counter.update(core(), 0)
            for time in (20, 40, 60, 80):
                counter.update(core(angle=-11), time)
            counter.update(interruption, 100)
            for time in (240, 260, 280):
                counter.update(core(angle=-11), time)
            self.assertAlmostEqual(counter._motion_min_angle, 0)

    def test_ordinary_negative_low_keeps_existing_shallow_return_rejection(self):
        counter = BasicMotionCounter()
        for time, angle in ((0, 0), (20, -7), (40, -7), (60, -7), (200, 60)):
            counter.update(core(angle=angle), time)
        self.assertAlmostEqual(counter._motion_min_angle, -7)
        self.assertEqual(counter.update(core(angle=10), 500).count, 0)
        self.assertEqual(counter.update(core(angle=0), 700).count, 1)

    def test_first_low_outlier_recovers_at_stable_real_low_without_backfilling(self):
        counter = BasicMotionCounter()
        for time, angle in ((0, -25), (200, 60), (400, 0), (500, 0), (600, 0)):
            self.assertEqual(counter.update(core(angle=angle), time).count, 0)
        counter.update(core(angle=60), 800)
        self.assertEqual(counter.update(core(), 1100).count, 1)

    def test_near_level_return_rebuilds_reference_without_backfilling(self):
        samples = ((0, -5.6), (200, 60), (400, 11), (500, 8), (600, 9))
        for mirror in (False, True):
            with self.subTest(mirror=mirror):
                counter = BasicMotionCounter()
                for time, angle in samples:
                    frame = transform(core(angle=angle), mirror=mirror)
                    result = counter.update(frame, time)
                    self.assertEqual(result.count, 0)
                self.assertEqual(result.issue, "低位参考变化，请复核")
                counter.update(transform(core(angle=60), mirror=mirror), 800)
                self.assertEqual(counter.update(frame, 1100).count, 1)

    def test_near_level_return_can_match_a_previously_counted_landing(self):
        for scale, mirror in ((1, False), (2, True)):
            with self.subTest(scale=scale, mirror=mirror):
                counter = BasicMotionCounter()
                samples = ((0, -5.6), (200, 60), (400, 5), (600, 60), (800, 9.5), (900, 9))
                for time, angle in samples:
                    frame = transform(core(angle=angle), scale=scale, mirror=mirror)
                    result = counter.update(frame, time)
                    self.assertEqual(result.count, int(time >= 400))
                landing = counter._last_counted_low
                self.assertEqual(counter.update(frame, 1000).count, 2)
                self.assertIs(counter._last_counted_low, landing)
                self.assertEqual(counter.update(frame, 1100).count, 2)

    def test_near_level_hover_still_cannot_score_after_a_counted_landing(self):
        counter = BasicMotionCounter()
        self.sequence([-5.6, 60, 0], interval=200, counter=counter)
        self.assertEqual(counter.count, 1)
        counter.update(core(angle=60), 600)
        for time in (800, 900, 1000):
            result = counter.update(core(angle=10), time)
            self.assertEqual(result.count, 1)
        self.assertEqual(result.issue, "低位参考变化，请复核")

    def test_low_reference_recovery_needs_continuous_observations(self):
        for missing_frame in (False, True):
            with self.subTest(missing_frame=missing_frame):
                counter = BasicMotionCounter()
                counter.update(core(angle=-5.6), 0)
                counter.update(core(angle=60), 200)
                counter.update(core(angle=9), 400)
                if missing_frame:
                    counter.update(None, 500)
                for time in (600, 700):
                    result = counter.update(core(angle=9), time)
                    self.assertEqual(result.count, 0)
                    self.assertNotEqual(result.issue, "低位参考变化，请复核")
                result = counter.update(core(angle=9), 800)
                self.assertEqual(result.count, 0)
                self.assertEqual(result.issue, "低位参考变化，请复核")

    def test_slow_return_pause_does_not_discard_a_valid_pending_cycle(self):
        counter = BasicMotionCounter()
        for time, angle in ((0, 0), (100, 20), (300, 60), (500, 25), (600, 25), (700, 25)):
            self.assertEqual(counter.update(core(angle=angle), time).count, 0)
        self.assertEqual(counter.update(core(), 900).count, 1)
        self.assertAlmostEqual(counter._motion_min_angle, 0)

    def test_unknown_hand_preserves_complete_cycle_and_flags_review(self):
        counter, _ = self.sequence([0, 20])
        hidden = core(angle=60)
        hidden[15] = Landmark(0, 0, 0)
        result = counter.update(hidden, 200)
        self.assertEqual(result.issue, "手位不清楚，请复核")
        self.assertNotIn("暂停", result.phase)
        counter.update(core(angle=25), 300)
        result = counter.update(core(), 400)
        self.assertEqual(result.count, 1)
        self.assertEqual(result.issue, "手位不清楚，请复核")

    def test_unknown_hand_at_return_counts_with_review(self):
        counter, _ = self.sequence([0, 20, 60, 20])
        hidden = core()
        hidden[15] = Landmark(0, 0, 0)
        result = counter.update(hidden, 400)
        self.assertEqual(result.count, 1)
        self.assertEqual(result.issue, "手位不清楚，请复核")
        for time in (500, 700, 900):
            self.assertEqual(counter.update(hidden, time).count, 1)

    def test_unknown_hands_never_hide_a_clear_foot_violation(self):
        counter = BasicMotionCounter()
        for time, up in ((0, False), (100, False), (300, True), (450, True), (650, False)):
            frame = pose(up=up, wrist=(0, 0, 0), ankle=(190, 70, 1))
            result = counter.update(frame, time)
            self.assertEqual(result.count, 0)
        self.assertEqual(result.issue, "脚部明显抬起")
        self.assertTrue(counter._form_blocked)

    def test_one_bad_hand_sample_does_not_cancel_complete_motion(self):
        counter, _ = self.sequence([0, 20])
        bad = core(angle=60)
        bad[15] = Landmark(220, 150, 1)
        result = counter.update(bad, 200)
        self.assertEqual(result.issue, "手部离开头侧，请复核")
        self.assertFalse(counter._form_blocked)
        counter.update(core(angle=25), 300)
        result = counter.update(core(), 400)
        self.assertEqual(result.count, 1)
        self.assertIn("请复核", result.issue)

    def test_clear_hand_violation_at_return_waits_for_confirmation(self):
        counter, _ = self.sequence([0, 20, 60, 20])
        bad = core()
        bad[15] = Landmark(220, 150, 1)
        self.assertEqual(counter.update(bad, 400).count, 0)
        self.assertEqual(counter.update(core(), 450).count, 1)

    def test_sustained_visible_hand_and_foot_violations_cancel_cycle(self):
        for bad in (pose(up=True, wrist=(220, 150, 1)), pose(up=True, ankle=(190, 70, 1))):
            with self.subTest(bad=bad):
                counter, _ = self.sequence([0, 20])
                for time in (200, 300, 400):
                    self.assertEqual(counter.update(bad, time).count, 0)
                self.assertTrue(counter._form_blocked)
                for time in (500, 565):
                    self.assertEqual(counter.update(core(), time).count, 0)
                self.assertFalse(counter._form_blocked)
                self.sequence([20, 60, 20, 0], counter=counter, start=600)
                self.assertEqual(counter.count, 1)

    def test_far_visible_hand_violation_is_checked_without_far_torso_chain(self):
        counter, _ = self.sequence([0, 20])
        bad = core(angle=60)
        bad[16] = Landmark(220, 150, 1)
        counter.update(bad, 200)
        self.assertIn("本次不计", counter.update(bad, 380).phase)
        self.assertEqual(counter.update(core(), 450).count, 0)

    def test_persistent_chest_hands_cannot_complete_cycle_at_any_scale(self):
        for scale, mirror in ((1, False), (2, True), (0.75, False)):
            with self.subTest(scale=scale, mirror=mirror):
                down = transform(core(), scale=scale, mirror=mirror)
                chest = transform(pose(up=True, wrist=(110, 110, 1)), scale=scale, mirror=mirror)
                counter = BasicMotionCounter()
                self.assertFalse(counter.can_start(chest))
                counter.update(down, 0)
                for time in (100, 200, 280):
                    self.assertEqual(counter.update(chest, time).count, 0)
                self.assertEqual(counter.update(down, 400).count, 0)

    def test_confirmed_violation_rearms_speech_after_low_recovery(self):
        backend = Mock(busy=False, failed=False)
        speech = TestSpeech(backend)
        counter, _ = self.sequence([0, 20])
        bad = pose(up=True, wrist=(220, 150, 1))
        for time in (200, 380):
            speech.observe_form(counter.update(bad, time), running=True)
        backend.play.assert_called_once_with("未抱头")
        for time in (400, 465):
            speech.observe_form(counter.update(core(), time), running=True)
        for time in (500, 680):
            speech.observe_form(counter.update(bad, time), running=True)
        self.assertEqual(backend.play.call_args_list, [call("未抱头"), call("未抱头")])

    def test_standing_and_out_of_order_timestamps_are_still_rejected(self):
        counter = BasicMotionCounter()
        standing = core(angle=30)
        standing[25] = Landmark(110, 250, 1)
        self.assertFalse(counter.can_start(standing))
        counter.update(core(angle=30), 100)
        with self.assertRaises(ValueError):
            counter.update(core(angle=45), 100)

    def test_explicit_and_global_switch_keep_previous_strict_standards(self):
        with patch("sport_vision.exercises.situp_basic.MOTION_STANDARDS_ENABLED", True):
            restored = BasicMotionCounter()
        for counter in (BasicMotionCounter(motion_standards=True), restored):
            with self.subTest(counter=counter):
                self.assertFalse(counter.can_start(core(angle=30)))
                counter.arm_confirmed_down(core())
                for time in (0, 100, 200):
                    self.assertEqual(counter.update(core(angle=45), time).count, 0)
                counter.update(core(up=True), 300)
                self.assertEqual(counter.update(core(up=True), 330).count, 1)
                for time, angle in ((400, 35), (500, 35), (600, 90), (700, 90)):
                    self.assertEqual(counter.update(core(angle=angle), time).count, 1)


class BalancedAttemptTests(unittest.TestCase):
    def attempt(self, seconds=60):
        attempt = CameraAttempt(prep_seconds=0, test_seconds=seconds, basic_mode=True)
        attempt.start(0)
        attempt.start_synchronised(1, 0.9, require_ready=False)
        return attempt

    def test_peak_rebound_counts_once_through_real_tracker_and_session(self):
        attempt = self.attempt()
        for index, angle in enumerate((0, 20, 40, 60, 70, 59, 70, 59, 40, 20, 0)):
            time = 1 + index * 0.1
            state = attempt.update([core(angle=angle)], time, time)
        self.assertEqual(state.result.count, 1)

    def test_unknown_hands_preserve_score_and_propagate_session_review(self):
        attempt = self.attempt()
        for index, angle in enumerate((0, 20, 60, 20, 0)):
            frame = core(angle=angle)
            if index == 2:
                frame[15] = Landmark(0, 0, 0)
            time = 1 + index * 0.1
            state = attempt.update([frame], time, time)
        self.assertEqual(state.result.count, 1)
        self.assertIn("手位不清楚，请复核", state.review_reasons)

    def test_long_missing_or_different_person_cannot_complete_old_cycle(self):
        for interrupted in ([], [core(angle=60, shift=500)]):
            attempt = self.attempt()
            attempt.update([core()], 1, 1)
            attempt.update([core(angle=60)], 1.2, 1.2)
            attempt.update(interrupted, 1.3, 1.3)
            self.assertEqual(attempt.update([core()], 1.6, 1.6).result.count, 0)
            attempt.update([core(angle=60)], 1.8, 1.8)
            self.assertEqual(attempt.update([core()], 2.0, 2.0).result.count, 1)

    def test_pending_high_at_deadline_is_never_added_by_finish_or_later_return(self):
        attempt = self.attempt(seconds=1)
        for time, angle in ((1, 0), (1.2, 60), (1.4, 0), (1.8, 60)):
            attempt.update([core(angle=angle)], time, time)
        self.assertEqual(attempt.snapshot(2, finalize=True).result.count, 1)
        self.assertEqual(attempt.update([core()], 2.02, 2.02).result.count, 1)


if __name__ == "__main__":
    unittest.main()
