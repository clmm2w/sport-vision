"""Deterministic tests for gym identity, scoring and result persistence."""

from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from tests.helpers.gym import pose
from unittest.mock import patch

from sport_vision.storage.gym_records import StationRecords
from sport_vision.cli.gym_station import GymAttempt, READY_WAIT_SECONDS, RESULT_SECONDS
from sport_vision.exercises.situp_counter import Landmark


class GymStationTests(unittest.TestCase):
    def setUp(self):
        temp = self.enterContext(TemporaryDirectory())
        self.database = Path(temp) / "attempts.sqlite3"
        records = self.enterContext(StationRecords(self.database, "mat-01"))
        self.calibration = SimpleNamespace(
            hip_zone=(125, 120, 175, 160), motion_zone=(65, 45, 235, 170)
        )
        self.cues = []
        self.attempt = GymAttempt(self.calibration, records, self.cues.append)
        self.attempt.student = "S001"
        self.attempt.prepare(0)

    def frame(self, time, *poses, marker_issue=""):
        self.attempt.observe(poses, time, time, marker_issue)

    def start(self):
        for tenth in range(1, 51):
            self.frame(tenth / 10, pose(), pose(shift=200))
        self.assertEqual(self.attempt.started_at, 5)
        self.assertIn("开始", self.cues)

    def saved(self):
        with closing(sqlite3.connect(self.database)) as connection:
            return connection.execute(
                "SELECT student_id, count, elapsed_seconds, status FROM attempts"
            ).fetchone()

    def test_first_rep_and_bystander_order(self):
        self.start()
        self.frame(5.1, pose(shift=200, up=True), pose(up=True))
        self.frame(5.2, pose(up=True), pose(shift=200))
        self.assertIn("1", self.cues)
        self.attempt.finish("early_stop", "操作员已提前结束测试。", 6)
        self.assertEqual(self.saved(), ("S001", 1, 1, "early_stop"))

    def test_start_waits_until_the_countdown_has_finished_speaking(self):
        self.attempt.start_allowed = False
        for tenth in range(1, 56):
            self.frame(tenth / 10, pose())
        self.assertIsNone(self.attempt.started_at)
        self.assertIsNone(self.saved())
        self.assertNotIn("开始", self.cues)
        self.attempt.start_allowed = True
        self.frame(5.6, pose())
        self.assertEqual(self.attempt.started_at, 5.6)
        self.assertIn("开始", self.cues)

    def test_short_occlusion_requires_new_bottom(self):
        self.start()
        self.frame(5.1, pose(up=True, obscured=True))
        self.frame(5.2, pose(up=True))
        self.frame(5.3, pose(up=True))
        self.assertEqual(self.attempt.count, 0)
        self.frame(5.4, pose())
        self.frame(5.5, pose())
        self.frame(5.6, pose(up=True))
        self.frame(5.7, pose(up=True))
        self.attempt.complete(65)
        self.assertEqual(self.saved(), ("S001", 1, 60, "review"))

    def test_intruder_never_contributes_a_rep(self):
        self.start()
        self.frame(5.1, pose(up=True))
        self.frame(5.2, pose(up=True), pose(shift=30, up=True))
        self.assertEqual(self.saved(), ("S001", 0, 0.2, "retake"))

    def test_visible_limb_crossing_the_zone_requires_retake(self):
        self.start()
        bystander = [Landmark(0, 0, 0)] * 33
        bystander[11] = Landmark(40, 130, 1)
        bystander[13] = Landmark(260, 130, 1)
        self.frame(5.1, pose(), bystander)
        self.assertEqual(self.saved(), ("S001", 0, 0.1, "retake"))

    def test_replacement_in_hip_zone_requires_retake(self):
        self.start()
        self.frame(5.1, pose(shift=23, up=True))
        self.assertEqual(self.saved(), ("S001", 0, 0.1, "retake"))

    def test_invalid_pose_at_start_does_not_create_an_attempt(self):
        for tenth in range(1, 50):
            self.frame(tenth / 10, pose())
        self.frame(5, pose(up=True))
        self.assertIsNone(self.saved())
        self.assertIsNone(self.attempt.prep_until)
        self.assertNotIn("开始", self.cues)

    def test_self_service_waits_for_one_ready_athlete_then_saves_and_expires(self):
        self.attempt = GymAttempt(
            self.calibration, self.attempt.records, self.cues.append, automatic=True
        )
        self.attempt.prepare(0)
        self.frame(5, pose(), pose(shift=30))
        self.assertIsNone(self.saved())
        self.assertNotIn("开始", self.cues)
        for tenth in range(51, 62):
            self.frame(tenth / 10, pose(), pose(shift=200))
        self.assertEqual(self.attempt.started_at, 6.1)
        self.assertEqual(self.cues.count("开始"), 1)
        self.frame(6.2, pose(up=True))
        self.frame(6.3, pose(up=True))
        for tenth in range(64, 661):
            self.frame(tenth / 10, pose())
        self.frame(66.1, pose())
        student, count, elapsed, status = self.saved()
        self.assertTrue(student.startswith("guest-"))
        self.assertEqual((count, elapsed, status), (1, 60, "completed"))
        self.assertFalse(self.attempt.result_expired(66.1))
        self.assertTrue(self.attempt.result_expired(66.1 + RESULT_SECONDS))

    def test_self_service_timeout_does_not_record_a_score(self):
        self.attempt = GymAttempt(
            self.calibration, self.attempt.records, self.cues.append, automatic=True
        )
        self.attempt.prepare(0)
        self.frame(5, pose(up=True))
        self.frame(5 + READY_WAIT_SECONDS, pose(up=True))
        self.assertIsNone(self.attempt.prep_until)
        self.assertIsNone(self.saved())
        self.assertNotIn("开始", self.cues)

    def test_device_interruption_preserves_confirmed_count(self):
        self.start()
        self.frame(5.1, pose(up=True))
        self.frame(5.2, pose(up=True))
        self.attempt.finish("equipment_interrupted", "Camera disconnected", 6)
        self.assertEqual(self.saved(), ("S001", 1, 1, "equipment_interrupted"))

    def test_full_minute_with_zero_and_late_frame(self):
        self.start()
        for tenth in range(51, 650):
            self.frame(tenth / 10, pose())
        self.frame(65, pose(up=True))
        self.frame(65.2, pose(up=True))
        self.assertEqual(self.saved(), ("S001", 0, 60, "completed"))

    def test_inference_delay_keeps_frames_captured_before_deadline(self):
        self.start()
        for tenth in range(51, 648):
            self.frame(tenth / 10, pose())
        self.attempt.observe([pose(up=True)], 64.8, 65.02, "")
        self.attempt.observe([pose(up=True)], 64.9, 65.12, "")
        self.assertEqual(self.attempt.count, 1)
        self.assertEqual(self.attempt.status, "")
        self.frame(65.2, pose(up=True))
        self.assertEqual(self.saved(), ("S001", 1, 60, "completed"))

    def test_missing_final_frames_require_review(self):
        self.start()
        for tenth in range(51, 647):
            self.frame(tenth / 10, pose())
        self.frame(65.1, pose(up=True))
        self.assertEqual(self.saved(), ("S001", 0, 60, "review"))
        self.assertIn("缺少摄像头画面", self.attempt.reason)

    def test_preparation_cancel_or_disconnect_never_creates_zero_score(self):
        for status in ("early_stop", "equipment_interrupted"):
            with self.subTest(status=status):
                attempt = GymAttempt(self.calibration, self.attempt.records, self.cues.append)
                attempt.student = "S002"
                attempt.prepare(0)
                attempt.finish(status, "Cancelled during preparation", 1)
                self.assertIsNone(self.saved())
                self.assertIsNone(attempt.attempt_id)
                self.assertTrue(any("无成绩" in line for line in attempt.lines(1)))
                self.assertIn("无成绩", self.cues[-1])

    def test_checkpoint_error_keeps_new_confirmed_count_for_final_save(self):
        self.start()
        self.frame(5.1, pose(up=True))
        with patch.object(
            self.attempt.records, "checkpoint", side_effect=sqlite3.OperationalError("Disk error")
        ):
            self.frame(5.2, pose(up=True))
        self.assertEqual(self.saved(), ("S001", 1, 0.2, "equipment_interrupted"))
        self.assertEqual(self.attempt.count, 1)
        self.assertTrue(self.attempt.saved)

    def test_failed_final_save_is_visible_and_blocks_automatic_next_student(self):
        self.start()
        self.frame(5.1, pose(up=True))
        self.frame(5.2, pose(up=True))
        self.attempt.automatic = True
        with patch.object(
            self.attempt.records, "finish", side_effect=sqlite3.OperationalError("Disk full")
        ):
            self.attempt.finish("early_stop", "Stopped", 6)
        self.assertEqual(self.attempt.count, 1)
        self.assertEqual(self.attempt.status, "storage_error")
        self.assertFalse(self.attempt.saved)
        self.assertFalse(self.attempt.result_expired(100))
        self.assertIn("成绩保存失败", self.attempt.lines(6))
        self.assertIn("保存失败", self.cues[-1])
        self.attempt.prepare(100)
        self.assertIsNone(self.attempt.prep_until)

    def test_failed_attempt_creation_does_not_begin_test(self):
        with patch.object(
            self.attempt.records, "start", side_effect=sqlite3.OperationalError("Disk full")
        ):
            for tenth in range(1, 51):
                self.frame(tenth / 10, pose())
        self.assertEqual(self.attempt.status, "storage_error")
        self.assertIsNone(self.attempt.started_at)
        self.assertIsNone(self.saved())
        self.assertNotIn("开始", self.cues)
        self.assertTrue(any("无成绩" in line for line in self.attempt.lines(5)))

    def test_reopening_records_recovers_last_checkpoint(self):
        with TemporaryDirectory() as directory:
            database = Path(directory) / "attempts.sqlite3"
            with StationRecords(database, "mat-02") as records:
                attempt_id = records.start("S002")
                records.checkpoint(attempt_id, 7, 19)
            with (
                StationRecords(database, "mat-02"),
                closing(sqlite3.connect(database)) as connection,
            ):
                saved = connection.execute(
                    "SELECT count, elapsed_seconds, status FROM attempts"
                ).fetchone()
            self.assertEqual(saved, (7, 19, "equipment_interrupted"))


if __name__ == "__main__":
    unittest.main()
