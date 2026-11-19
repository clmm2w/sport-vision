"""使用真实四路控制器验证班级名单、连续换组和中断恢复。"""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from sport_vision.application.quad_controller import QuadController
from sport_vision.storage.client_records import ClientRecords
from tests.helpers.quad import Bell, Clock, ManualStation


class ClassFlowTests(unittest.TestCase):
    def test_two_cameras_group_class_as_two_two_one(self):
        self.group._command(
            "connect",
            dict(
                lanes=[dict(source=i, device_key=str(i), station_id=str(i + 1)) for i in range(2)]
            ),
        )
        self.step()
        self.import_class()
        for expected in (("001", "002"), ("003", "004"), ("005",)):
            self.assertEqual(
                tuple(row["student_id"] for row in self.state()["assigned_students"]), expected
            )
            self.start()
            self.finish()
            self.group._command("next", {})
            self.step()
        self.assertEqual(self.state()["class_roster"]["completed"], 5)
        self.assertEqual(len(self.group._records.list_attempts()), 5)
        self.assertFalse(self.state()["can_prepare"])

    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.clock = Clock()
        self.events = []
        self.enterContext(patch("sport_vision.application.controller.draw_overlay"))
        self.group = self.make_controller()
        self.connect()

    def make_controller(self):
        group = QuadController(
            lambda *event: self.events.append(event),
            self.directory,
            station_factory=lambda callback, **kw: ManualStation(callback, clock=self.clock, **kw),
            clock=self.clock,
            bell_factory=Bell,
            start_thread=False,
        )
        group._initialize()
        self.addCleanup(lambda: [station._dispose() for station in group.stations])
        group._drain()
        return group

    def connect(self):
        self.group._command(
            "connect", dict(lanes=[dict(source=i, device_key=str(i)) for i in range(4)])
        )
        self.step()

    def step(self, seconds=0):
        self.clock.now += seconds
        for station in self.group.stations:
            station.frame()
        self.group._drain()
        self.group._tick()
        self.group._drain()

    def state(self):
        self.group._publish(force=True)
        return next(value for kind, value in reversed(self.events) if kind == "state")

    def import_class(self, size=5):
        path = self.directory / "七年级一班.csv"
        path.write_text(
            "学生编号,姓名\n" + "".join(f"{i:03d},同学{i}\n" for i in range(1, size + 1)),
            encoding="utf-8-sig",
        )
        self.group._command("import_roster", dict(path=str(path), class_name="七年级一班"))
        return self.state()["class_roster"]["class_id"]

    def prepare(self):
        self.group._command(
            "prepare",
            dict(
                # 班级模式使用持久化名单，不能被界面残留身份覆盖。
                students=[dict(student_id="错误身份", student_name="错误姓名")] * 4,
                recording_enabled=False,
                speech_enabled=False,
            ),
        )
        self.group._drain()

    def start(self):
        self.prepare()
        for _ in range(36):
            self.step(0.1)
        self.assertEqual(self.group._phase, "scheduled")
        self.step(self.group._start_at - self.clock.now)
        self.assertEqual(self.group._phase, "running")

    def finish(self):
        for _ in range(601):
            self.step(0.1)
        self.assertEqual(self.group._phase, "finished")
        self.assertTrue(self.group._can_next())

    def test_five_students_finish_as_four_and_one_without_anonymous_records(self):
        class_id = self.import_class()
        first = self.state()["assigned_students"]
        self.assertEqual([row["student_id"] for row in first], ["001", "002", "003", "004"])
        self.start()
        self.finish()
        first_ids = {row["attempt_id"] for row in self.group._rows}
        self.assertEqual(self.state()["class_roster"]["completed"], 4)
        self.group._command("next", {})
        self.step()
        state = self.state()
        self.assertEqual([row["student_id"] for row in state["assigned_students"]], ["005"])
        self.assertEqual([row["active"] for row in state["lanes"]], [True, False, False, False])
        self.start()
        self.assertIsNone(self.group.stations[1]._attempt)
        self.finish()
        self.group._command("next", {})
        self.step()
        state = self.state()
        self.assertEqual(state["class_roster"]["completed"], 5)
        self.assertEqual(state["assigned_students"], [])
        self.assertFalse(state["can_prepare"])
        self.assertEqual(state["class_roster"]["pending"], 0)
        with self.assertRaises(ValueError):
            self.prepare()
        records = ClientRecords(self.directory / "records.sqlite3").list_attempts()
        self.assertEqual(len(records), 5)
        self.assertEqual({row["student_id"] for row in records}, {f"{i:03d}" for i in range(1, 6)})
        self.assertEqual({row["class_id"] for row in records}, {class_id})
        self.assertEqual(len({row["group_id"] for row in records}), 2)
        self.assertTrue(first_ids.issubset({row["attempt_id"] for row in records}))
        self.assertTrue(all(row["end_reason"] == "completed" for row in records))
        self.assertTrue(
            all(row["student_name"] == f"同学{int(row['student_id'])}" for row in records)
        )

    def test_partial_group_needs_only_its_assigned_camera(self):
        self.import_class(size=1)
        for station in self.group.stations[1:]:
            station.command("disconnect")
        self.group._drain()
        self.assertTrue(self.state()["can_prepare"])
        self.start()
        self.finish()
        self.assertEqual(len(self.group._rows), 1)
        self.assertEqual(self.group._rows[0]["student_id"], "001")

    def test_reset_keeps_same_students_and_preserves_retry_history(self):
        self.import_class()
        assigned = self.state()["assigned_students"]
        self.start()
        original_ids = {row["attempt_id"] for row in self.group._rows}
        self.group._command("reset", {})
        for _ in range(4):
            self.step(0.1)
        self.assertFalse(self.group._rows)
        self.assertEqual(self.state()["assigned_students"], assigned)
        self.assertEqual(self.state()["class_roster"]["completed"], 0)
        # 重新打开页面或查看名单会刷新进度，不能把复位后的原组打散。
        self.group._command("refresh_roster", {})
        self.assertEqual(self.state()["assigned_students"], assigned)
        self.prepare()
        rows = self.group._rows
        self.assertEqual([row["student_id"] for row in rows], ["001", "002", "003", "004"])
        self.assertTrue(original_ids.isdisjoint({row["attempt_id"] for row in rows}))
        self.assertEqual({row["retry_of"] for row in rows}, original_ids)

    def test_rejected_preparation_can_reset_and_retry_without_losing_students(self):
        self.import_class(size=2)
        self.group.stations[1].reject_prepare = True
        self.prepare()
        self.step()
        self.assertEqual(self.group._phase, "finished")
        self.assertTrue(all(row["count"] is None for row in self.group._rows))
        self.group._command("reset", {})
        for _ in range(4):
            self.step(0.1)
        self.group.stations[1].reject_prepare = False
        self.start()
        self.finish()
        self.assertEqual(self.state()["class_roster"]["completed"], 2)
        self.assertEqual(len(self.group._records.list_attempts()), 4)

    def test_failed_save_does_not_advance_assignment(self):
        self.import_class()
        self.start()
        assigned = self.state()["assigned_students"]
        with patch.object(self.group._records, "finish", side_effect=OSError("模拟写盘失败")):
            self.group._command("stop", {})
            self.step()
            with self.assertRaises(ValueError):
                self.group._command("next", {})
            self.assertEqual(self.state()["assigned_students"], assigned)
            self.assertFalse(self.state()["can_next"])
        self.group._command("retry_save", {})
        self.step()
        self.assertTrue(self.group._can_next())
        self.assertEqual(self.state()["assigned_students"], assigned)

    def test_active_group_rejects_import_and_class_switch(self):
        class_id = self.import_class()
        self.prepare()
        with self.assertRaises(ValueError):
            self.group._command("select_class", dict(class_id=""))
        with self.assertRaises(ValueError):
            self.group._command("import_roster", dict(path="另一个班.csv"))
        self.assertEqual(self.state()["class_roster"]["class_id"], class_id)
        self.assertEqual(len(self.group._rows), 4)

    def test_reopening_class_uses_saved_results_and_skips_completed_students(self):
        class_id = self.import_class()
        self.start()
        self.finish()
        self.group._command("next", {})
        self.step()
        self.group = self.make_controller()
        self.group._command("select_class", dict(class_id=class_id))
        state = self.state()
        self.assertEqual(state["class_roster"]["class_name"], "七年级一班")
        self.assertEqual(state["class_roster"]["completed"], 4)
        self.assertEqual([row["student_id"] for row in state["assigned_students"]], ["005"])

    def test_teacher_retake_joins_remaining_students_without_overwriting_original(self):
        self.import_class()
        self.start()
        self.finish()
        original = self.group._rows[0]
        self.group._records.review(original["attempt_id"], original["count"], decision="retake")
        self.group._command("next", {})
        self.step()
        self.assertEqual(
            [row["student_id"] for row in self.state()["assigned_students"]], ["005", "001"]
        )
        self.start()
        retry = next(row for row in self.group._rows if row["student_id"] == "001")
        self.assertEqual(retry["retry_of"], original["attempt_id"])
        self.assertNotEqual(retry["attempt_id"], original["attempt_id"])
        self.finish()
        self.assertEqual(self.state()["class_roster"]["completed"], 5)
        self.assertEqual(self.group._records.get(original["attempt_id"])["review_status"], "retake")
        self.assertEqual(len(self.group._records.list_attempts()), 6)

    def test_reset_during_pending_group_change_is_rejected_without_sticking(self):
        self.import_class()
        self.start()
        self.finish()
        self.group._command("next", {})
        # 子机位的完成回执尚在事件队列中，尚不能开始另一种清组操作。
        with self.assertRaises(ValueError):
            self.group._command("reset", {})
        self.step()
        state = self.state()
        self.assertFalse(state["resetting"])
        self.assertEqual([row["student_id"] for row in state["assigned_students"]], ["005"])
        self.assertTrue(state["can_prepare"])

    def test_next_during_pending_reset_is_rejected_and_same_group_can_retry(self):
        self.import_class(size=2)
        self.prepare()
        self.group._command("stop", {})
        self.step()
        self.assertEqual(self.group._phase, "finished")
        self.group._command("reset", {})
        with self.assertRaises(ValueError):
            self.group._command("next", {})
        for _ in range(4):
            self.step(0.1)
        state = self.state()
        self.assertFalse(state["resetting"])
        self.assertEqual([row["student_id"] for row in state["assigned_students"]], ["001", "002"])
        self.assertTrue(state["can_prepare"])

    def test_normal_completed_group_rejects_reset_and_keeps_results_for_next(self):
        self.import_class()
        self.start()
        self.finish()
        original_ids = {row["attempt_id"] for row in self.group._rows}
        with self.assertRaises(ValueError):
            self.group._command("reset", {})
        state = self.state()
        self.assertFalse(state["resetting"])
        self.assertEqual(state["class_roster"]["completed"], 4)
        self.assertEqual({row["attempt_id"] for row in self.group._rows}, original_ids)
        self.group._command("next", {})
        self.step()
        self.assertEqual([row["student_id"] for row in self.state()["assigned_students"]], ["005"])

    def test_deadline_with_one_failed_save_rejects_reset_until_results_are_saved(self):
        self.import_class(size=2)
        self.start()
        store = self.group._records
        original_finish = store.finish
        failed_id = self.group._rows[1]["attempt_id"]

        def finish_with_one_failure(attempt_id, **kwargs):
            if attempt_id == failed_id:
                raise OSError("模拟第二机位写盘失败")
            return original_finish(attempt_id, **kwargs)

        with patch.object(store, "finish", side_effect=finish_with_one_failure):
            self.step(60.1)
            self.assertTrue(self.group._bell_rang)
            self.assertFalse(self.group._can_next())
            with self.assertRaises(ValueError):
                self.group._command("reset", {})
            self.assertFalse(self.state()["resetting"])
        self.group._command("retry_save", {})
        self.step()
        self.assertTrue(self.group._can_next())
        self.assertEqual(self.state()["class_roster"]["completed"], 2)


if __name__ == "__main__":
    unittest.main()
