"""Basic motion accepts relaxed form but never bridges missing motion."""

import unittest
from unittest.mock import patch

from sport_vision.exercises.situp_basic import BasicMotionCounter, FullFrameTracker
from sport_vision.application.situp_camera import CameraAttempt
from sport_vision.exercises.situp_counter import Landmark
from tests.helpers.poses import pose, both_sides, transform, core


class BasicCounterTests(unittest.TestCase):
    def setUp(self):
        standards = patch("sport_vision.exercises.situp_basic.MOTION_STANDARDS_ENABLED", True)
        standards.start()
        self.addCleanup(standards.stop)

    def test_high_confirms_at_30ms_but_low_still_requires_65ms(self):
        counter = BasicMotionCounter()
        counter.arm_confirmed_down(core())
        self.assertEqual(counter.update(core(up=True), 0).count, 0)
        self.assertEqual(counter.update(core(up=True), 29).count, 0)
        self.assertEqual(counter.update(core(up=True), 30).count, 1)
        self.assertEqual(counter.update(core(up=True), 60).count, 1)
        for time in (100, 130, 164):
            counter.update(core(), time)
            self.assertTrue(counter._needs_down)
        counter.update(core(), 165)
        self.assertFalse(counter._needs_down)
        self.assertEqual(counter.update(core(up=True), 200).count, 1)
        self.assertEqual(counter.update(core(up=True), 230).count, 2)

    def test_high_confirmation_must_be_continuous_for_30ms(self):
        counter = BasicMotionCounter()
        counter.arm_confirmed_down(core())
        for time, frame in (
            (0, core(up=True)),
            (20, core(up=True)),
            (25, core()),
            (40, core(up=True)),
            (69, core(up=True)),
        ):
            self.assertEqual(counter.update(frame, time).count, 0)
        self.assertEqual(counter.update(core(up=True), 70).count, 1)

    def feedback_sequence(self, frames):
        counter = BasicMotionCounter()
        counter.arm_confirmed_down(core())
        results = [counter.update(frame, i * 100) for i, frame in enumerate(frames)]
        return counter, [r.issue for r in results if r.issue in ("未躺平", "未坐起")]

    def test_incomplete_rise_warns_only_after_confirmed_return(self):
        counter, warnings = self.feedback_sequence(
            [core(angle=30)] * 3 + [core()] * 4 + [core(up=True)] * 2
        )
        self.assertEqual(warnings, ["未坐起"])
        self.assertEqual(counter.count, 1)

    def test_incomplete_return_warns_only_when_rising_again(self):
        counter, warnings = self.feedback_sequence(
            [core(up=True)] * 2
            + [core(angle=25)] * 3
            + [core(up=True)] * 5
            + [core()] * 3
            + [core(up=True)] * 2
        )
        self.assertEqual(warnings, ["未躺平"])
        self.assertEqual(counter.count, 2)

    def test_normal_slow_motion_and_jitter_have_no_incomplete_warning(self):
        counter, warnings = self.feedback_sequence(
            [core(angle=a) for a in (0, 10, 20, 30, 30, 35, 30, 50)]
            + [core(up=True)] * 2
            + [core(angle=a) for a in (70, 50, 30, 30, 35, 20, 10, 0, 0)]
        )
        self.assertEqual(warnings, [])
        self.assertEqual(counter.count, 1)

    def test_tracking_loss_does_not_become_incomplete_motion_warning(self):
        for frames in (
            [core(angle=30), None, core(), core(), core()],
            [core(up=True), core(up=True), None, core(angle=25), core(up=True), core(up=True)],
        ):
            _, warnings = self.feedback_sequence(frames)
            self.assertEqual(warnings, [])

    def test_counts_with_visible_head_hands_without_elbows_or_ankles_and_does_not_repeat(self):
        counter = BasicMotionCounter()
        self.assertTrue(counter.can_start(core()))
        counter.arm_confirmed_down(core())
        for i in range(5):
            counter.update(core(up=True), i * 100)
        self.assertEqual(counter.count, 1)
        for i, frame in enumerate((core(), core(), core(up=True), core(up=True)), 5):
            counter.update(frame, i * 100)
        self.assertEqual(counter.count, 2)

    def test_small_rocking_and_upright_only_do_not_count(self):
        for frames in ([core(up=True)] * 5, [core(), core(), core(angle=25), core(angle=25)]):
            counter = BasicMotionCounter()
            for i, frame in enumerate(frames):
                counter.update(frame, i * 100)
            self.assertEqual(counter.count, 0)

    def test_missing_frame_large_gap_and_side_switch_require_new_down(self):
        for interruption in ("missing", "gap", "side"):
            with self.subTest(interruption=interruption):
                counter = BasicMotionCounter()
                counter.arm_confirmed_down(core())
                counter.update(core(up=True), 100)
                if interruption == "missing":
                    counter.update(None, 200)
                elif interruption == "gap":
                    counter.update(core(up=True), 1000)
                else:
                    counter.update(pose(up=True, other_side=True), 200)
                counter.update(core(up=True), 1100)
                counter.update(core(up=True), 1200)
                self.assertEqual(counter.count, 0)
                for t, frame in (
                    (1300, core()),
                    (1400, core()),
                    (1500, core(up=True)),
                    (1600, core(up=True)),
                ):
                    counter.update(frame, t)
                self.assertEqual(counter.count, 1)

    def test_short_frame_gap_does_not_discard_clear_motion(self):
        counter = BasicMotionCounter()
        counter.arm_confirmed_down(core())
        counter.update(core(up=True), 100)
        counter.update(core(up=True), 500)
        self.assertEqual(counter.count, 1)

    def test_standing_or_bending_over_is_not_a_situp(self):
        counter = BasicMotionCounter()
        standing = core()
        standing[25] = Landmark(110, 220, 1)
        self.assertFalse(counter.can_start(standing))
        counter.arm_confirmed_down(core())
        standing[11] = Landmark(110, 90, 1)
        counter.update(standing, 100)
        counter.update(standing, 200)
        self.assertEqual(counter.count, 0)

    def test_one_clear_side_is_enough_when_other_side_disagrees(self):
        counter = BasicMotionCounter()
        other = [
            Landmark(p.x, p.y, 0.8 if p.visibility else 0) for p in pose(up=True, other_side=True)
        ]
        self.assertTrue(counter.can_start(both_sides(core(), other)))

    def test_low_return_tolerates_initial_projection_offset_but_rejects_half_return(self):
        counter = BasicMotionCounter()
        counter.arm_confirmed_down(core(angle=-4))
        frames = (
            core(angle=75),
            core(angle=75),
            core(angle=12),
            core(angle=12),
            core(angle=75),
            core(angle=75),
            core(angle=29),
            core(angle=29),
            core(angle=75),
            core(angle=75),
        )
        for i, frame in enumerate(frames):
            counter.update(frame, i * 100)
        self.assertEqual(counter.count, 2)

    def test_recently_verified_hand_occlusion_does_not_restart_low_confirmation(self):
        counter = BasicMotionCounter()
        counter.arm_confirmed_down(core())
        for t in (0, 100):
            counter.update(core(up=True), t)
        hidden = core()
        hidden[15] = Landmark(0, 0, 0)
        counter.update(core(), 200)
        self.assertIn("已就位", counter.update(hidden, 280).phase)
        self.assertEqual(counter.update(core(up=True), 350).count, 1)
        self.assertEqual(counter.update(core(up=True), 420).count, 2)

    def test_unknown_hands_cannot_arm_without_recent_clear_hand_or_persist_forever(self):
        hidden = core()
        hidden[15] = Landmark(0, 0, 0)
        counter = BasicMotionCounter()
        for t in (0, 100, 200):
            counter.update(hidden, t)
        for t in (300, 400):
            self.assertEqual(counter.update(core(up=True), t).count, 0)
        counter = BasicMotionCounter()
        counter.arm_confirmed_down(core())
        counter.update(core(), 0)
        for t in (100, 200, 300, 400, 500):
            counter.update(hidden, t)
        for t in (600, 700):
            self.assertEqual(counter.update(core(up=True), t).count, 0)

    def test_recovery_needs_one_low_hold_and_hidden_hands_cannot_clear_violation(self):
        counter = BasicMotionCounter()
        counter.arm_confirmed_down(core())
        away = core(up=True)
        away[15] = Landmark(200, 180, 1)
        counter.update(away, 0)
        counter.update(away, 100)
        counter.update(away, 180)
        hidden = core()
        hidden[15] = Landmark(0, 0, 0)
        for t in (200, 300):
            counter.update(hidden, t)
        self.assertTrue(counter._form_blocked)
        counter.update(core(), 400)
        self.assertIn("已就位", counter.update(core(), 465).phase)
        counter.update(core(up=True), 500)
        self.assertEqual(counter.update(core(up=True), 565).count, 1)

    def test_short_hand_occlusion_requires_a_verified_return_before_counting(self):
        counter = BasicMotionCounter()
        counter.arm_confirmed_down(core())
        counter.update(core(up=True), 0)
        hidden = core(up=True)
        hidden[15] = Landmark(0, 0, 0)
        self.assertEqual(counter.update(hidden, 100).count, 0)
        self.assertEqual(counter.update(core(up=True), 150).count, 1)
        self.assertEqual(counter.update(core(up=True), 215).count, 1)

    def test_occlusion_over_150ms_requires_new_high_confirmation(self):
        counter = BasicMotionCounter()
        counter.arm_confirmed_down(core())
        counter.update(core(up=True), 0)
        hidden = core(up=True)
        hidden[15] = Landmark(0, 0, 0)
        self.assertEqual(counter.update(hidden, 100).count, 0)
        self.assertEqual(counter.update(core(up=True), 151).count, 0)
        self.assertEqual(counter.update(core(up=True), 181).count, 1)

    def test_missing_low_sample_still_restarts_65ms_confirmation(self):
        counter = BasicMotionCounter()
        counter.update(core(), 0)
        counter.update(None, 30)
        counter.update(core(), 50)
        counter.update(core(), 114)
        self.assertTrue(counter._needs_down)
        counter.update(core(), 115)
        self.assertFalse(counter._needs_down)

    def test_one_bad_knee_frame_does_not_erase_verified_high(self):
        counter = BasicMotionCounter()
        counter.arm_confirmed_down(core())
        counter.update(core(up=True), 0)
        bad = core(up=True)
        bad[25] = Landmark(110, 250, 1)
        self.assertEqual(counter.update(bad, 20).count, 0)
        self.assertEqual(counter.update(core(up=True), 40).count, 1)

    def test_persistent_standing_pose_cannot_complete_pending_situp(self):
        counter = BasicMotionCounter()
        counter.arm_confirmed_down(core())
        counter.update(core(up=True), 0)
        bad = core(up=True)
        bad[25] = Landmark(110, 250, 1)
        for time in (20, 80, 120):
            self.assertEqual(counter.update(bad, time).count, 0)
        for time in (140, 180):
            self.assertEqual(counter.update(core(up=True), time).count, 0)

    def test_shallow_initial_low_cannot_start(self):
        counter = BasicMotionCounter()
        self.assertFalse(counter.can_start(core(angle=25)))
        self.assertIn("肩背", counter.readiness_issue(core(angle=25)))
        for i, frame in enumerate((core(angle=25), core(angle=25), core(up=True), core(up=True))):
            counter.update(frame, i * 100)
        self.assertEqual(counter.count, 0)

    def test_curl_and_backward_rise_fail_position_checks(self):
        curled = core(up=True)
        curled[11] = Landmark(85, 115, 1)  # 54 degrees, but insufficient forward travel.
        backward = core(up=True)
        backward[11] = Landmark(50, 70, 1)
        for frame in (curled, backward):
            counter = BasicMotionCounter()
            counter.arm_confirmed_down(core())
            for t in (0, 100, 200):
                self.assertEqual(counter.update(frame, t).count, 0)
            counter.update(core(up=True), 300)
            self.assertEqual(counter.update(core(up=True), 400).count, 1)

    def test_disabled_hip_lift_check_allows_motion_without_invalidating_cycle(self):
        for scale, mirror in ((1, False), (2, True), (0.75, False)):
            with self.subTest(scale=scale, mirror=mirror):
                down = transform(core(), scale=scale, mirror=mirror)
                raised = core(up=True)
                raised[23] = Landmark(110, 130, 1)
                raised = transform(raised, scale=scale, mirror=mirror)
                counter = BasicMotionCounter()
                counter.arm_confirmed_down(down)
                for time, frame in (
                    (0, raised),
                    (100, raised),
                    (200, down),
                    (300, down),
                    (400, raised),
                    (500, raised),
                ):
                    result = counter.update(frame, time)
                    self.assertNotIn("臀", result.issue + result.phase)
                    self.assertEqual(counter._form_blocked, "")
                self.assertEqual(result.count, 2)

    @patch("sport_vision.exercises.situp_basic.HIP_LIFT_CHECK_ENABLED", True)
    def test_explicitly_restored_hip_rule_still_invalidates_and_recovers(self):
        for hip, reason in (((110, 130), "臀部明显离垫"),):
            for scale, mirror in ((1, False), (2, True), (0.75, False)):
                with self.subTest(hip=hip, scale=scale, mirror=mirror):
                    down = transform(core(), scale=scale, mirror=mirror)
                    up = transform(core(up=True), scale=scale, mirror=mirror)
                    bad = core(up=True)
                    bad[23] = Landmark(*hip, 1)
                    bad = transform(bad, scale=scale, mirror=mirror)
                    counter = BasicMotionCounter()
                    counter.arm_confirmed_down(down)
                    for t, frame in (
                        (0, up),
                        (100, up),
                        (200, down),
                        (300, down),
                        (400, bad),
                        (500, bad),
                    ):
                        result = counter.update(frame, t)
                    self.assertEqual(result.issue, reason)
                    self.assertIn("本次不计", result.phase)
                    for t in (600, 700):
                        self.assertEqual(counter.update(up, t).count, 1)
                    for t, frame in (
                        (800, down),
                        (900, down),
                        (1000, down),
                        (1100, up),
                        (1200, up),
                    ):
                        result = counter.update(frame, t)
                    self.assertEqual(result.count, 2)

    def test_single_hip_jitter_does_not_block_counting(self):
        counter = BasicMotionCounter()
        counter.arm_confirmed_down(core())
        bad = core(up=True)
        bad[23] = Landmark(110, 130, 1)
        self.assertEqual(counter.update(bad, 0).count, 0)
        self.assertEqual(counter.update(core(up=True), 29).count, 0)
        self.assertEqual(counter.update(core(up=True), 30).count, 1)

    def test_horizontal_slide_and_direction_change_are_not_form_violations(self):
        for hip in ((135, 150), (155, 150)):
            counter = BasicMotionCounter()
            counter.arm_confirmed_down(core())
            frame = core(up=True)
            frame[23] = Landmark(*hip, 1)
            for t in (0, 100, 200):
                result = counter.update(frame, t)
                self.assertEqual(result.issue, "")
                self.assertEqual(counter._form_blocked, "")

    def test_partial_return_above_low_threshold_still_cannot_rearm(self):
        counter = BasicMotionCounter()
        counter.arm_confirmed_down(core())
        for i, frame in enumerate(
            (
                core(up=True),
                core(up=True),
                core(angle=35),
                core(angle=35),
                core(up=True),
                core(up=True),
            )
        ):
            counter.update(frame, i * 100)
        self.assertEqual(counter.count, 1)

    def test_brief_dropout_keeps_low_but_requires_fresh_high_confirmation(self):
        counter = BasicMotionCounter()
        counter.arm_confirmed_down(core())
        counter.update(core(angle=20), 0)
        counter.update(core(up=True), 100)
        self.assertEqual(counter.update(None, 200).count, 0)
        self.assertEqual(counter.update(core(up=True), 300).count, 0)
        self.assertEqual(counter.update(core(up=True), 400).count, 1)
        counter.update(None, 500)
        counter.update(core(up=True), 600)
        self.assertEqual(counter.update(core(up=True), 700).count, 1)

    def test_repeated_missing_frames_do_not_extend_grace_forever(self):
        for recovered in (351, 700):
            with self.subTest(recovered=recovered):
                counter = BasicMotionCounter()
                counter.arm_confirmed_down(core())
                counter.update(core(angle=20), 0)
                for t in (100, 200, 300):
                    counter.update(None, t)
                counter.update(core(up=True), recovered)
                counter.update(core(up=True), recovered + 100)
                self.assertEqual(counter.count, 0)

    def test_dropout_before_low_confirmation_does_not_arm(self):
        counter = BasicMotionCounter()
        counter.update(core(), 0)
        counter.update(None, 100)
        counter.update(core(up=True), 200)
        counter.update(core(up=True), 300)
        self.assertEqual(counter.count, 0)

    def test_grace_still_rejects_out_of_order_timestamps(self):
        counter = BasicMotionCounter()
        counter.arm_confirmed_down(core())
        counter.update(core(), 100)
        counter.update(None, 200)
        with self.assertRaises(ValueError):
            counter.update(None, 200)

    def test_hands_away_reject_cycle_even_if_returned_before_sitting_up(self):
        counter = BasicMotionCounter()
        counter.arm_confirmed_down(core())
        away = core(angle=25)
        away[15] = Landmark(180, 120, 1)
        counter.update(away, 100)
        result = counter.update(away, 200)
        self.assertIn("手部离开头侧", result.phase)
        counter.update(away, 280)
        counter.update(core(up=True), 400)
        counter.update(core(up=True), 450)
        self.assertEqual(counter.count, 0)
        for t in (500, 600, 700):
            counter.update(core(), t)
        counter.update(core(up=True), 800)
        self.assertEqual(counter.update(core(up=True), 900).count, 1)

    def test_hidden_hands_never_confirm_a_rise_and_long_loss_requires_new_low(self):
        counter = BasicMotionCounter()
        counter.arm_confirmed_down(core())
        hidden = core(up=True)
        hidden[15] = Landmark(0, 0, 0)
        for t in (100, 200, 300, 600):
            self.assertEqual(counter.update(hidden, t).count, 0)
        counter.update(core(up=True), 700)
        self.assertEqual(counter.update(core(up=True), 800).count, 0)

    def test_single_bad_hand_sample_does_not_discard_whole_motion(self):
        counter = BasicMotionCounter()
        counter.arm_confirmed_down(core())
        counter.update(core(angle=20), 0)
        noisy = core(angle=30)
        noisy[15] = Landmark(200, 200, 1)
        counter.update(noisy, 100)
        counter.update(core(up=True), 150)
        self.assertEqual(counter.update(core(up=True), 250).count, 1)

    def test_one_clear_hand_away_rejects_even_when_other_is_near_head(self):
        counter = BasicMotionCounter()
        down = both_sides(core(), pose(other_side=True))
        counter.arm_confirmed_down(down)
        up = both_sides(core(up=True), pose(up=True, other_side=True, wrist=(220, 150, 1)))
        counter.update(up, 100)
        counter.update(up, 200)
        self.assertEqual(counter.count, 0)

    def test_foreshortened_torso_does_not_make_head_side_hand_a_violation(self):
        counter = BasicMotionCounter()
        counter.arm_confirmed_down(core())
        frame = core(up=True)
        frame[11] = Landmark(110, 130, 1)
        frame[15] = Landmark(144, 80, 1)
        self.assertEqual(counter._form_status(frame), ("", False))

    def test_uncertain_far_hand_does_not_override_one_clear_near_hand(self):
        counter = BasicMotionCounter()
        counter.arm_confirmed_down(core())
        frame = both_sides(core(up=True), pose(up=True, other_side=True))
        frame[15] = Landmark(230, 150, 0.6)
        self.assertEqual(counter._form_status(frame), ("", False))
        counter.update(frame, 0)
        self.assertEqual(counter.update(frame, 30).count, 1)

    def test_hand_jitter_under_180ms_pauses_but_does_not_discard_low(self):
        counter = BasicMotionCounter()
        counter.arm_confirmed_down(core())
        bad = pose(up=True, wrist=(220, 150, 1))
        for time in (0, 50, 100, 179):
            self.assertEqual(counter.update(bad, time).count, 0)
            self.assertFalse(counter._form_blocked)
        counter.update(core(up=True), 180)
        self.assertEqual(counter.update(core(up=True), 210).count, 1)

    def test_sustained_clear_hand_violation_still_blocks_at_180ms(self):
        counter = BasicMotionCounter()
        counter.arm_confirmed_down(core())
        bad = pose(up=True, wrist=(220, 150, 1))
        counter.update(bad, 0)
        counter.update(bad, 180)
        self.assertEqual(counter._form_blocked, "手部离开头侧")
        for time in (200, 250):
            self.assertEqual(counter.update(core(up=True), time).count, 0)

    def test_leg_kick_rejects_motion_and_keeps_previous_count(self):
        counter = BasicMotionCounter()
        counter.arm_confirmed_down(pose())
        counter.update(pose(up=True), 100)
        counter.update(pose(up=True), 200)
        counter.update(pose(), 300)
        counter.update(pose(), 400)
        kick = pose(ankle=(190, 80, 1))
        counter.update(kick, 500)
        rejected = counter.update(kick, 600)
        self.assertIn("脚部明显抬起", rejected.phase)
        counter.update(pose(up=True), 700)
        self.assertEqual(counter.update(pose(up=True), 800).count, 1)


class BasicAttemptTests(unittest.TestCase):
    def test_invalid_first_low_does_not_lock_identity(self):
        attempt = CameraAttempt(prep_seconds=0, basic_mode=True)
        attempt.start(0)
        attempt.start_synchronised(1, 0.9, require_ready=False)
        wrong = core(shift=200)
        wrong[15] = Landmark(0, 300, 1)
        attempt.update([wrong], 1, 1)
        self.assertTrue(attempt._awaiting_lock)
        attempt.update([core()], 1.03, 1.03)
        attempt.update([core()], 1.095, 1.095)
        self.assertFalse(attempt._awaiting_lock)
        attempt.update([core(up=True)], 1.13, 1.13)
        self.assertEqual(attempt.update([core()], 1.45, 1.45).result.count, 1)

    @patch("sport_vision.exercises.situp_basic.MOTION_STANDARDS_ENABLED", True)
    def test_cue_start_locks_single_athlete_without_400ms_low_wait(self):
        attempt = CameraAttempt(prep_seconds=0, basic_mode=True)
        attempt.start(0)
        attempt.start_synchronised(1, 0.9, require_ready=False)
        for time in (1, 1.03, 1.064):
            attempt.update([core()], time, time)
            self.assertTrue(attempt.session._counter._needs_down)
        attempt.update([core()], 1.065, 1.065)
        self.assertFalse(attempt._awaiting_lock)
        self.assertFalse(attempt.session._counter._needs_down)
        attempt.update([core(up=True)], 1.1, 1.1)
        self.assertEqual(attempt.update([core(up=True)], 1.13, 1.13).result.count, 1)
        self.assertEqual(attempt.deadline, 61)

    def test_cue_start_while_upright_or_missing_never_invents_a_repetition(self):
        attempt = CameraAttempt(prep_seconds=0, basic_mode=True)
        attempt.start(0)
        attempt.start_synchronised(1, 0.9, require_ready=False)
        attempt.update([], 1, 1)
        self.assertTrue(attempt._awaiting_lock)
        for time in (1.02, 1.1, 1.2):
            self.assertEqual(attempt.update([core(up=True)], time, time).result.count, 0)
        self.assertTrue(attempt._awaiting_lock)
        for time in (1.3, 1.365):
            attempt.update([core()], time, time)
        self.assertFalse(attempt._awaiting_lock)
        attempt.update([core(up=True)], 1.4, 1.4)
        self.assertEqual(attempt.update([core()], 1.7, 1.7).result.count, 1)

    def test_cue_lock_rejects_ambiguity_and_discards_prestart_frames(self):
        attempt = CameraAttempt(prep_seconds=0, basic_mode=True)
        attempt.start(0)
        attempt.start_synchronised(1, 0.9, require_ready=False)
        attempt.update([core()], 0.95, 1.01)
        self.assertTrue(attempt._awaiting_lock)
        attempt.update([core(), core(shift=500)], 1.02, 1.02)
        self.assertTrue(attempt._awaiting_lock)
        self.assertEqual(attempt.session._counter.count, 0)

    def test_cue_lock_requires_stable_candidate_after_conflicting_lows(self):
        attempt = CameraAttempt(prep_seconds=0, basic_mode=True)
        attempt.start(0)
        attempt.start_synchronised(1, 0.9, require_ready=False)
        wrong = core(shift=120)
        attempt.update([core(), wrong], 1, 1)
        attempt.update([wrong], 1.02, 1.02)
        self.assertTrue(attempt._awaiting_lock)
        attempt.update([core()], 1.04, 1.04)
        attempt.update([core()], 1.12, 1.12)
        self.assertFalse(attempt._awaiting_lock)
        attempt.update([core(up=True)], 1.3, 1.3)
        self.assertEqual(attempt.update([core()], 1.5, 1.5).result.count, 1)
        self.assertEqual(attempt.deadline, 61)

    def test_cue_start_can_select_one_low_among_other_people(self):
        attempt = CameraAttempt(prep_seconds=0, basic_mode=True)
        attempt.start(0)
        attempt.start_synchronised(1, 0.9, require_ready=False)
        bystander = core(up=True, shift=100)
        attempt.update([bystander], 1, 1)
        self.assertTrue(attempt._awaiting_lock)
        attempt.update([bystander, core()], 1.1, 1.1)
        self.assertFalse(attempt._awaiting_lock)
        attempt.update([core(up=True), bystander], 1.3, 1.3)
        state = attempt.update([bystander, core()], 1.5, 1.5)
        self.assertEqual(state.result.count, 1)

    def test_overlapping_hip_and_knee_cannot_claim_an_empty_station(self):
        attempt = CameraAttempt(prep_seconds=0, basic_mode=True)
        attempt.start(0)
        phantom = core(shift=300)
        phantom[25] = Landmark(412, 145, 1)
        self.assertTrue(BasicMotionCounter().can_start(phantom))
        for timestamp in (0, 0.45, 0.8):
            attempt.update([phantom], timestamp, timestamp)
            self.assertFalse(attempt.ready)
            self.assertIsNone(attempt.landmarks)

        attempt.start_synchronised(1, 0.9, require_ready=False)
        self.assertFalse(attempt.scheduled_ready)
        for timestamp in (1, 1.1, 1.2):
            state = attempt.update([phantom], timestamp, timestamp)
            self.assertEqual((state.phase, state.result.count), ("running", 0))
            self.assertTrue(attempt._awaiting_lock)
            self.assertEqual(attempt.feedback, "请在垫上做好准备，让肩、髋、膝清晰入镜")

        athlete = core()
        attempt.update([phantom, athlete], 1.3, 1.3)
        self.assertFalse(attempt._awaiting_lock)
        self.assertIs(attempt.landmarks, athlete)
        self.assertEqual(attempt.deadline, 61)

    def test_foreshortened_thigh_can_lock_after_stable_confirmation(self):
        tracker = FullFrameTracker()
        projected = core()
        projected[25] = Landmark(110, 120, 1)
        self.assertTrue(BasicMotionCounter().can_start(projected))
        for timestamp in (0, 0.15):
            result = tracker.observe([projected], timestamp, wait_for_low=False)
            self.assertFalse(result.ready)
            self.assertIsNone(result.landmarks)
        tracker.observe([], 0.2, wait_for_low=False)
        self.assertFalse(tracker.observe([projected], 0.25, wait_for_low=False).ready)
        self.assertFalse(tracker.observe([projected], 0.66, wait_for_low=False).ready)
        for timestamp in (0.81, 0.96):
            self.assertFalse(tracker.observe([projected], timestamp, wait_for_low=False).ready)
        self.assertTrue(tracker.observe([projected], 1.07, wait_for_low=False).ready)
        self.assertTrue(tracker.lock())

    def test_two_ready_people_are_ambiguous_even_at_different_scales(self):
        tracker = FullFrameTracker()
        near = core()
        far = transform(core(shift=300), scale=0.4)
        for timestamp, frames in ((0, [near, far]), (0.5, [far, near])):
            result = tracker.observe(frames, timestamp)
            self.assertFalse(result.ready)
            self.assertIsNone(result.landmarks)
        self.assertFalse(tracker.lock())

    def test_identity_survives_projected_torso_shrink_and_visible_side_change(self):
        tracker = FullFrameTracker()
        tracker.observe([core()], 0)
        self.assertTrue(tracker.observe([core()], 0.41).ready)
        self.assertTrue(tracker.lock())
        short = core(up=True)
        short[11] = Landmark(110, 130, 1)
        self.assertIsNotNone(tracker.observe([short], 0.5).landmarks)
        other = pose(up=True, other_side=True)
        self.assertIsNotNone(tracker.observe([other], 0.6).landmarks)
        self.assertIsNone(tracker.observe([core(up=True, shift=500)], 0.7).landmarks)

    def start_attempt(self):
        attempt = CameraAttempt(prep_seconds=0, test_seconds=60, basic_mode=True)
        attempt.start(0)
        for t in (0, 0.2, 0.4, 0.6):
            state = attempt.update([core()], t, t)
        self.assertEqual(state.phase, "running")
        return attempt

    def test_waiting_does_not_time_out(self):
        attempt = CameraAttempt(basic_mode=True)
        attempt.start(0)
        state = attempt.update([core(up=True)], 100, 100)
        self.assertEqual(state.phase, "waiting")
        self.assertFalse(state.test_started)

    def test_loss_and_ambiguity_pause_keep_count_and_recover(self):
        for interrupted in (
            [],
            [core(up=True), core(up=True, shift=5)],
            [core(up=True, shift=500)],
        ):
            attempt = self.start_attempt()
            attempt.update([core(up=True)], 0.7, 0.7)
            attempt.update([core()], 1.0, 1.0)
            state = attempt.update(interrupted, 1.1, 1.1)
            self.assertEqual((state.phase, state.result.count), ("running", 1))
            for t in (1.5, 1.6):
                state = attempt.update([core(up=True)], t, t)
            self.assertEqual(state.result.count, 1)
            for t, frame in (
                (1.7, core()),
                (1.8, core()),
                (1.9, core(up=True)),
                (2.0, core(up=True)),
                (2.2, core()),
            ):
                state = attempt.update([frame], t, t)
            self.assertEqual(state.result.count, 2)
            self.assertEqual(state.end_reason, "")

    def test_background_person_and_order_do_not_change_locked_athlete(self):
        attempt = self.start_attempt()
        attempt.update([core(up=True, shift=500), core(up=True)], 0.7, 0.7)
        state = attempt.update([core(), core(shift=500)], 1.0, 1.0)
        self.assertEqual(state.result.count, 1)
        self.assertEqual(state.phase, "running")

    def test_frame_gap_does_not_invalidate_attempt(self):
        attempt = self.start_attempt()
        state = attempt.update([core(up=True)], 3, 3)
        self.assertEqual(state.phase, "running")
        self.assertEqual(state.result.count, 0)

    def test_clearer_continuity_wins_over_offset_duplicate_detection(self):
        attempt = self.start_attempt()
        duplicate = core(up=True, shift=30)
        attempt.update([duplicate, core(up=True)], 0.7, 0.7)
        state = attempt.update([core(), core(shift=30)], 1.0, 1.0)
        self.assertEqual(state.result.count, 1)
        self.assertEqual(state.phase, "running")

    def test_visible_bystander_cannot_take_over_after_athlete_disappears(self):
        attempt = self.start_attempt()
        attempt.update([core(shift=30), core(up=True)], 0.7, 0.7)
        for time, frame in ((0.8, core(shift=30)), (0.9, core(up=True, shift=30))):
            state = attempt.update([frame], time, time)
            self.assertEqual(state.result.count, 0)
            self.assertIsNone(attempt.landmarks)
        for time, frame in ((1.0, core()), (1.2, core(up=True)), (1.4, core())):
            state = attempt.update([frame], time, time)
        self.assertEqual(state.result.count, 1)

    def test_close_competitor_discards_motion_even_during_brief_overlap(self):
        attempt = self.start_attempt()
        attempt.update([core(up=True)], 0.7, 0.7)
        attempt.update([core(up=True, shift=5), core(up=True)], 0.8, 0.8)
        self.assertIsNone(attempt.landmarks)
        attempt.update([core(up=True, shift=5), core(up=True)], 0.82, 0.82)
        self.assertIsNone(attempt.landmarks)
        state = attempt.update([core()], 1.0, 1.0)
        self.assertEqual(state.result.count, 0)
        attempt.update([core(up=True)], 1.2, 1.2)
        self.assertEqual(attempt.update([core()], 1.4, 1.4).result.count, 1)

    def test_isolated_overlap_skips_the_frame_until_the_same_athlete_is_clear(self):
        attempt = self.start_attempt()
        attempt.update([core(up=True)], 0.7, 0.7)
        state = attempt.update([core(), core(shift=5)], 0.86, 0.86)
        self.assertIsNone(attempt.landmarks)
        self.assertEqual(state.result.count, 0)
        state = attempt.update([core()], 0.9, 0.9)
        self.assertEqual(state.result.count, 1)

    def test_short_repeated_overlap_can_resume_the_same_athletes_cycle(self):
        attempt = self.start_attempt()
        for timestamp in (0.76, 0.8):
            state = attempt.update([core(up=True), core(up=True, shift=5)], timestamp, timestamp)
            self.assertIsNone(attempt.landmarks)
            self.assertEqual(state.result.count, 0)
        attempt.update([core(up=True)], 0.84, 0.84)
        self.assertIsNotNone(attempt.landmarks)
        self.assertEqual(attempt.update([core()], 1.0, 1.0).result.count, 1)

    def test_same_hip_does_not_match_with_different_leg_positions(self):
        tracker = FullFrameTracker()
        tracker.observe([pose()], 0)
        self.assertTrue(tracker.observe([pose()], 0.41).ready)
        self.assertTrue(tracker.lock())
        impostor = pose(up=True, knee=(110, 203, 1), ankle=(110, 246, 1))
        result = tracker.observe([impostor], 0.5)
        self.assertIsNone(result.landmarks)
        self.assertFalse(result.identity_uncertain)
        self.assertTrue(tracker.observe([impostor], 0.8).identity_uncertain)

    def test_visible_hips_can_signal_overlap_without_measurable_legs(self):
        tracker = FullFrameTracker()
        tracker.observe([core()], 0)
        self.assertTrue(tracker.observe([core()], 0.41).ready)
        self.assertTrue(tracker.lock())
        partial_bystander = [Landmark(0, 0, 0)] * 33
        partial_bystander[23] = Landmark(114, 150, 1)
        result = tracker.observe([partial_bystander, core(up=True)], 0.5)
        self.assertIsNone(result.landmarks)
        result = tracker.observe([partial_bystander, core(up=True)], 0.6)
        self.assertTrue(result.identity_uncertain)

    def test_pose_without_hips_never_used_as_athlete_and_requires_low_after_loss(self):
        tracker = FullFrameTracker()
        tracker.observe([core()], 0)
        self.assertTrue(tracker.observe([core()], 0.41).ready)
        self.assertTrue(tracker.lock())
        partial = pose(up=True)
        partial[23] = Landmark(0, 0, 0)
        brief = tracker.observe([partial], 0.5)
        self.assertIsNone(brief.landmarks)
        self.assertFalse(brief.identity_uncertain)
        recovered_high = tracker.observe([core(up=True)], 0.8)
        self.assertIsNone(recovered_high.landmarks)
        self.assertTrue(recovered_high.identity_uncertain)
        self.assertIsNotNone(tracker.observe([core()], 0.9).landmarks)

    def test_continuous_slide_still_obeys_fixed_area(self):
        tracker = FullFrameTracker()
        tracker.observe([core()], 0)
        self.assertTrue(tracker.observe([core()], 0.41).ready)
        self.assertTrue(tracker.lock())
        for index, shift in enumerate(range(10, 81, 10)):
            timestamp = 0.5 + index * 0.1
            self.assertIsNotNone(tracker.observe([core(shift=shift)], timestamp).landmarks)
        self.assertIsNone(tracker.observe([core(shift=90)], 1.3).landmarks)

    def test_recovery_uses_latest_confirmed_low_after_continuous_slide(self):
        tracker = FullFrameTracker()
        tracker.observe([core()], 0)
        self.assertTrue(tracker.observe([core()], 0.41).ready)
        self.assertTrue(tracker.lock())
        for index, shift in enumerate(range(10, 61, 10)):
            timestamp = 0.5 + index * 0.1
            self.assertIsNotNone(tracker.observe([core(shift=shift)], timestamp).landmarks)
        tracker.confirm_low(core(shift=60))
        tracker.observe([], 1.1)
        self.assertIsNone(tracker.observe([core(up=True, shift=60)], 1.5).landmarks)
        self.assertIsNone(tracker.observe([core()], 1.6).landmarks)
        self.assertIsNotNone(tracker.observe([core(shift=60)], 1.7).landmarks)


if __name__ == "__main__":
    unittest.main()
