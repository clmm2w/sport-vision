"""Camera athlete selection with bystanders, interruptions and restart."""

import unittest
from unittest.mock import patch

from sport_vision.application.situp_camera import CameraAttempt
from sport_vision.exercises.situp_counter import Landmark
from tests.helpers.poses import pose


HIP = (90, 130, 130, 170)
MOTION = (20, 70, 220, 180)


def shifted(frame, distance):
    return [Landmark(point.x + distance, point.y, point.visibility) for point in frame]


class CameraAttemptTests(unittest.TestCase):
    def setUp(self):
        self.attempt = CameraAttempt(HIP, MOTION, prep_seconds=1, test_seconds=2)
        self.attempt.start(0)

    def start_ready(self):
        for tenth in range(11):
            timestamp = tenth / 10
            state = self.attempt.update([pose(), shifted(pose(up=True), 300)], timestamp, timestamp)
        self.assertEqual(state.phase, "running")
        self.assertTrue(state.test_started)
        self.assertEqual(state.result.count, 0)

    def test_outside_people_and_detection_order_do_not_interrupt_counting(self):
        self.start_ready()
        self.attempt.update([shifted(pose(), 300), pose(up=True)], 1.1, 1.1)
        state = self.attempt.update([pose(up=True), shifted(pose(up=True), 300)], 1.2, 1.2)
        self.assertEqual(state.result.count, 1)
        self.assertEqual(state.review_reasons, ())
        self.assertEqual(self.attempt.landmarks[23], pose(up=True)[23])

    def test_intruder_discards_pending_rep_and_preserves_prior_score(self):
        self.start_ready()
        for timestamp, frame in (
            (1.1, pose(up=True)),
            (1.2, pose(up=True)),
            (1.3, pose()),
            (1.4, pose()),
            (1.5, pose(up=True)),
        ):
            self.attempt.update([frame], timestamp, timestamp)
        state = self.attempt.update([pose(up=True), shifted(pose(up=True), 30)], 1.6, 1.6)
        self.assertEqual(
            (state.phase, state.result.count, state.end_reason), ("finished", 1, "retake_required")
        )
        self.assertTrue(state.review_reasons)
        frozen = self.attempt.update([pose(up=True)], 1.7, 1.7)
        self.assertEqual(frozen, state)

    def test_limb_crossing_zone_also_requires_retake(self):
        self.start_ready()
        intruder = [Landmark(0, 0, 0)] * 33
        intruder[11] = Landmark(0, 100, 1)
        intruder[13] = Landmark(240, 100, 1)
        state = self.attempt.update([pose(up=True), intruder], 1.1, 1.1)
        self.assertEqual(state.end_reason, "retake_required")
        self.assertEqual(state.result.count, 0)

    def test_replacement_and_missing_athlete_never_use_outside_person(self):
        for frames in ([shifted(pose(up=True), 22)], [shifted(pose(up=True), 300)]):
            with self.subTest(frames=frames):
                self.setUp()
                self.start_ready()
                state = self.attempt.update(frames, 1.1, 1.1)
                self.assertEqual(state.end_reason, "retake_required")
                self.assertEqual(state.result.count, 0)

    def test_countdown_and_unready_waiting_never_count(self):
        for tenth in range(15):
            timestamp = tenth / 10
            state = self.attempt.update([pose(up=True)], timestamp, timestamp)
            self.assertEqual(state.result.count, 0)
        self.assertEqual(state.phase, "waiting")
        self.assertFalse(state.test_started)
        self.assertEqual(state.review_reasons, ())
        for tenth in range(15, 26):
            timestamp = tenth / 10
            state = self.attempt.update([pose()], timestamp, timestamp)
        self.assertEqual(state.phase, "running")
        self.assertEqual(state.elapsed_seconds, 0)

    def test_scoring_cannot_start_before_spoken_countdown_finishes(self):
        self.attempt.start_allowed = False
        for tenth in range(16):
            timestamp = tenth / 10
            state = self.attempt.update([pose()], timestamp, timestamp)
        self.assertEqual(state.phase, "waiting")
        self.assertFalse(state.test_started)
        self.attempt.start_allowed = True
        state = self.attempt.update([pose()], 1.6, 1.6)
        self.assertTrue(state.test_started)
        self.assertEqual(state.elapsed_seconds, 0)

    def test_stale_ready_frame_cannot_start_test(self):
        for tenth in range(10):
            timestamp = tenth / 10
            self.attempt.update([pose()], timestamp, timestamp)
        state = self.attempt.update([pose()], 1, 1.3)
        self.assertEqual(state.phase, "waiting")
        self.assertFalse(state.test_started)
        state = self.attempt.update([pose()], 1.1, 1.31)
        self.assertEqual(state.phase, "running")

    def test_prestart_timeout_manual_end_and_device_fault_have_no_score(self):
        for reason in ("early_stop", "equipment_interrupted", "timeout"):
            with self.subTest(reason=reason):
                self.setUp()
                if reason == "timeout":
                    state = self.attempt.snapshot(21)
                    self.assertEqual(state.end_reason, "not_ready")
                else:
                    if reason == "equipment_interrupted":
                        self.attempt.review("Camera disconnected")
                    self.attempt.finish(reason, 0.5)
                    state = self.attempt.snapshot(0.6)
                    self.assertEqual(state.end_reason, reason)
                self.assertFalse(state.test_started)
                self.assertEqual(state.result.count, 0)
                self.assertEqual(state.elapsed_seconds, 0)

    def test_restart_releases_old_identity(self):
        self.start_ready()
        self.attempt.update([pose(), shifted(pose(), 30)], 1.1, 1.1)
        self.assertTrue(self.attempt.start(2))
        for tenth in range(20, 31):
            timestamp = tenth / 10
            state = self.attempt.update([shifted(pose(), 10)], timestamp, timestamp)
        self.assertEqual(state.phase, "running")
        state = self.attempt.update([shifted(pose(up=True), 10)], 3.1, 3.1)
        state = self.attempt.update([shifted(pose(up=True), 10)], 3.2, 3.2)
        self.assertEqual(state.result.count, 1)
        self.assertEqual(state.review_reasons, ())

    def test_short_joint_loss_discards_pending_rep_and_allows_fresh_bottom(self):
        self.start_ready()
        hidden = pose(up=True, wrist=(120, 83, 0))
        self.attempt.update([pose(up=True)], 1.1, 1.1)
        self.attempt.update([hidden], 1.2, 1.2)
        for timestamp in (1.3, 1.4):
            state = self.attempt.update([pose(up=True)], timestamp, timestamp)
        self.assertEqual(state.result.count, 0)
        for timestamp, frame in (
            (1.5, pose()),
            (1.6, pose()),
            (1.7, pose(up=True)),
            (1.8, pose(up=True)),
        ):
            state = self.attempt.update([frame], timestamp, timestamp)
        self.assertEqual(state.result.count, 1)
        self.assertTrue(state.review_reasons)
        self.assertEqual(state.phase, "running")

    def test_postdeadline_intruder_or_gap_does_not_call_tracker(self):
        self.start_ready()
        for tenth in range(11, 30):
            timestamp = tenth / 10
            self.attempt.update([pose()], timestamp, timestamp)
        with patch.object(
            self.attempt.tracker, "observe", side_effect=AssertionError("Past deadline")
        ):
            state = self.attempt.update([pose(up=True), shifted(pose(), 30)], 3.5, 3.5)
        self.assertEqual(state.end_reason, "completed")
        self.assertEqual(state.elapsed_seconds, 2)
        self.assertEqual(state.review_reasons, ())

    def test_predeadline_capture_with_late_inference_can_confirm_rep(self):
        self.start_ready()
        for tenth in range(11, 28):
            timestamp = tenth / 10
            self.attempt.update([pose()], timestamp, timestamp)
        self.attempt.update([pose(up=True)], 2.8, 2.8)
        state = self.attempt.update([pose(up=True)], 2.9, 3.05)
        self.assertEqual(state.phase, "running")
        self.assertEqual(state.result.count, 1)
        state = self.attempt.update([], 3.1, 3.1)
        self.assertEqual(state.end_reason, "completed")
        self.assertEqual(state.result.count, 1)


if __name__ == "__main__":
    unittest.main()
