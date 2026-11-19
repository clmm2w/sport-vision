"""班级单人记录、项目进度隔离与重测关联。"""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from sport_vision.storage.class_roster import ClassRoster
from tests.helpers.quad import Clock, ManualStation


class SingleRosterTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.roster = ClassRoster(self.directory / "records.sqlite3")
        self.records = self.roster.records
        self.class_id = self.roster.import_students(
            [
                dict(class_name="七年级一班", student_id=f"{i:03}", student_name=f"同学{i}")
                for i in range(1, 4)
            ]
        )[0]["class_id"]

    def create(self, exercise="situp", student_id="001"):
        return self.records.create_attempt(
            exercise, student_id, "界面错误姓名", class_id=self.class_id, recording_enabled=False
        )

    def finish(self, row, *, reason=None, started=True):
        return self.records.finish(
            row["attempt_id"],
            count=2 if started else None,
            elapsed=60 if started else 0,
            started=started,
            end_reason=reason or ("released" if row["exercise"] == "pullup" else "completed"),
            review_reasons=[],
            video_path=None,
            video_error="",
            recording_enabled=False,
        )

    def test_two_projects_advance_independently_and_use_roster_identity(self):
        situp = self.create()
        self.assertEqual(situp["student_name"], "同学1")
        self.assertEqual(situp["class_name"], "七年级一班")
        self.assertIsNone(situp["group_id"])
        self.finish(situp)
        self.assertEqual(self.roster.get_class(self.class_id)["completed"], 1)
        self.assertEqual(self.roster.get_class(self.class_id, "pullup")["waiting"], 3)
        self.assertEqual(self.roster.next_students(self.class_id)[0]["student_id"], "002")
        self.assertEqual(self.roster.next_students(self.class_id, "pullup")[0]["student_id"], "001")
        self.finish(self.create("pullup"))
        self.assertEqual(self.roster.get_class(self.class_id, "pullup")["completed"], 1)
        self.assertEqual(self.roster.get_class(self.class_id)["completed"], 1)

    def test_station_prepare_binds_class_before_recording_or_counting(self):
        station = ManualStation(
            lambda *_: None,
            clock=Clock(),
            data_dir=self.directory,
            managed_records=self.records,
        )
        self.addCleanup(station._dispose)
        with patch("sport_vision.application.controller.draw_overlay"):
            station.command("connect", source=0, exercise="situp")
            station.frame()
            station.command(
                "prepare",
                class_id=self.class_id,
                student_id="001",
                student_name="错误姓名",
                speech_enabled=False,
                recording_enabled=False,
            )
        self.assertEqual(station._attempt["class_id"], self.class_id)
        self.assertEqual(station._attempt["student_name"], "同学1")
        self.assertIsNone(station._attempt["group_id"])

    def test_retake_targets_latest_attempt_of_same_project(self):
        situp = self.finish(self.create())
        pullup = self.finish(self.create("pullup"))
        self.roster.request_retake(situp["attempt_id"])
        self.assertEqual(self.records.get(pullup["attempt_id"])["review_status"], "pending")
        retry = self.create()
        self.assertEqual(retry["retry_of"], situp["attempt_id"])
        self.finish(retry)
        self.roster.request_retake(situp["attempt_id"])
        self.assertEqual(self.records.get(retry["attempt_id"])["review_status"], "retake")
        self.assertEqual(self.roster.get_class(self.class_id, "pullup")["completed"], 1)

    def test_invalid_or_completed_student_cannot_allocate_another_record(self):
        with self.assertRaises(ValueError):
            self.create(student_id="未知学生")
        row = self.create()
        with self.assertRaises(ValueError):
            self.create()
        self.finish(row)
        with self.assertRaises(ValueError):
            self.create()
        self.assertEqual(len(self.records.list_attempts()), 1)

    def test_quad_situp_ignores_pullup_result_and_keeps_its_own_retry_link(self):
        original = self.finish(self.create())
        self.roster.request_retake(original["attempt_id"])
        self.finish(self.create("pullup"))
        group = self.records.create_group(
            [dict(station_id="1", student_id="001")],
            class_id=self.class_id,
            recording_enabled=False,
        )
        self.assertEqual(group[0]["retry_of"], original["attempt_id"])
        self.assertEqual(group[0]["exercise"], "situp")

    def test_unstarted_and_interrupted_students_remain_available_after_reopening(self):
        self.finish(self.create(), reason="early_stop", started=False)
        second = self.finish(self.create(student_id="002"), reason="equipment_interrupted")
        self.records.review(second["attempt_id"], 2, "回看确认成绩有效")
        reopened = ClassRoster(self.directory / "records.sqlite3")
        progress = reopened.get_class(self.class_id)
        self.assertEqual((progress["completed"], progress["retake"]), (1, 1))
        self.assertEqual(
            [s["student_id"] for s in reopened.next_students(self.class_id)], ["003", "001"]
        )
