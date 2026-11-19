"""单人班级名单导入、逐人推进、保存门槛及项目切换。"""

import gc
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "minimal" if os.name == "nt" else "offscreen")

try:
    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtWidgets import QApplication, QDialog
    from sport_vision.desktop.window import StationWindow
    from sport_vision.storage.class_roster import ClassRoster

    QT_AVAILABLE = True
except ImportError:
    QT_AVAILABLE = False


class Controller:
    def __init__(self, callback, **_kwargs):
        self.callback, self.commands = callback, []

    def command(self, name, **kwargs):
        self.commands.append((name, kwargs))

    def close(self):
        self.callback("closed", None)


@unittest.skipUnless(QT_AVAILABLE, "未安装桌面组件")
class SingleRosterDesktopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.owns_app = QApplication.instance() is None
        cls.app = QApplication.instance() or QApplication([])

    @classmethod
    def tearDownClass(cls):
        if cls.owns_app:
            import shiboken6

            cls.app.closeAllWindows()
            cls.app.processEvents()
            QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
            gc.collect()
            shiboken6.delete(cls.app)
            cls.app = None

    def pump(self, condition=None):
        condition = condition or (lambda: not self.window.jobs.busy)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            self.app.processEvents()
            if condition():
                return
            time.sleep(0.005)
        self.fail("界面后台任务未完成")

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name)
        self.store = ClassRoster(self.path / "records.sqlite3")
        self.class_id = self.store.import_students(
            [
                dict(class_name="七年级一班", student_id=f"{i:03}", student_name=f"同学{i}")
                for i in range(1, 3)
            ]
        )[0]["class_id"]
        self.window = StationWindow(self.path, controller_factory=Controller)
        self.window.quad._factory = Controller
        self.window.show()
        self.pump()
        self.panel = self.window.single_roster
        self.window._apply_state(
            dict(initialized=True, connected=True, model_ready=True, phase="ready", attempt=None)
        )

    def tearDown(self):
        self.pump()
        self.window.close()
        self.pump(lambda: not self.window.isVisible())
        self.window.deleteLater()
        self.app.processEvents()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        self.temp.cleanup()

    def select(self):
        self.panel.refresh(assign=True, class_id=self.class_id)
        self.pump()

    def finish(self, student_id):
        row = self.store.records.create_attempt(
            "situp", student_id, class_id=self.class_id, recording_enabled=False
        )
        row = self.store.records.finish(
            row["attempt_id"],
            count=3,
            elapsed=60,
            started=True,
            end_reason="completed",
            review_reasons=[],
            video_path=None,
            video_error="",
            recording_enabled=False,
        )
        self.window._apply_state(
            dict(attempt=row, phase="finished", record_status="saved", can_next=True)
        )
        self.pump()
        return row

    def test_selection_fills_roster_identity_and_sends_class_id_to_prepare(self):
        self.select()
        self.assertEqual(self.window.student_id.text(), "001")
        self.assertEqual(self.window.student_name.text(), "同学1")
        self.assertFalse(self.window.student_id.isEnabled())
        self.window._prepare()
        name, values = self.window.controller.commands[-1]
        self.assertEqual(name, "prepare")
        self.assertEqual((values["class_id"], values["student_id"]), (self.class_id, "001"))

    def test_next_waits_for_disposition_and_ack_then_finishes_whole_class(self):
        self.select()
        for index in (1, 2):
            self.finish(f"{index:03}")
            self.assertFalse(self.window.next_button.isEnabled())
            before = len(self.window.controller.commands)
            self.window._next()
            self.assertEqual(len(self.window.controller.commands), before)
            self.window._defer()
            self.window._next()
            self.assertTrue(self.panel.advancing)
            self.assertEqual(self.window.student_id.text(), f"{index:03}")
            self.window._apply_state(dict(attempt=None, phase="ready", can_next=False))
            self.pump()
        self.assertIsNone(self.panel.student)
        self.assertEqual(self.panel.snapshot["completed"], 2)
        self.assertFalse(self.window.prepare_button.isEnabled())
        self.assertIn("已测完", self.window.feedback.text())

    def test_save_failure_and_rejected_next_keep_current_student(self):
        self.select()
        row = self.finish("001")
        self.window._apply_state(dict(record_status="failed", can_next=False))
        self.window._defer()
        self.window._next()
        self.assertFalse(self.panel.advancing)
        self.assertEqual(self.window.student_id.text(), "001")
        self.window._apply_state(dict(attempt=row, record_status="saved", can_next=True))
        self.pump()
        self.window._defer()
        self.window._next()
        self.panel.command_done(dict(token="single_class_next", accepted=False))
        self.assertFalse(self.panel.advancing)
        self.assertEqual(self.window.student_id.text(), "001")

    def test_switch_project_reloads_its_own_pending_student(self):
        self.select()
        self.finish("001")
        self.window._defer()
        self.window._next()
        self.window._apply_state(dict(attempt=None, phase="ready", can_next=False))
        self.pump()
        self.assertEqual(self.window.student_id.text(), "002")
        self.window.exercise.setCurrentIndex(self.window.exercise.findData("pullup"))
        self.pump()
        self.assertEqual(self.panel.snapshot["exercise"], "pullup")
        self.assertEqual(self.window.student_id.text(), "001")

    def test_import_csv_into_single_page_and_lock_during_active_attempt(self):
        path = self.path / "二班.csv"
        path.write_text("学生编号,姓名\n007,张同学\n", encoding="utf-8-sig")
        with (
            patch(
                "sport_vision.desktop.single_roster.QFileDialog.getOpenFileName",
                return_value=(str(path), ""),
            ) as choose,
            patch(
                "sport_vision.desktop.single_roster.RosterImportDialog.exec",
                return_value=QDialog.Accepted,
            ),
        ):
            self.panel.import_roster()
            self.pump()
        self.assertIn("*.csv", choose.call_args.args[3])
        self.assertEqual(self.window.student_id.text(), "007")
        self.assertEqual(self.panel.snapshot["class_name"], "二班")
        self.window._apply_state(dict(attempt={"attempt_id": "active"}, phase="running"))
        self.assertFalse(self.panel.picker.isEnabled())
        self.assertFalse(self.panel.import_button.isEnabled())

    def test_delayed_project_state_cannot_leave_roster_for_previous_project(self):
        self.select()
        self.window.exercise.setCurrentIndex(self.window.exercise.findData("pullup"))
        # 模拟后台切换模型期间最后一份旧项目状态先到达界面。
        self.window._apply_state(dict(exercise="situp"))
        self.window._apply_state(dict(exercise="pullup"))
        self.pump()
        self.assertEqual(self.panel.snapshot["exercise"], "pullup")
        self.assertFalse(self.panel.busy)

    def test_manual_mode_restores_editable_identity(self):
        self.select()
        self.panel.refresh(assign=True, class_id="")
        self.pump()
        self.assertTrue(self.window.student_id.isEnabled())
        self.assertEqual(self.window.student_id.text(), "")

    def test_single_class_history_retake_returns_to_single_page(self):
        record = self.finish("001")
        self.window._apply_state(dict(attempt=None, phase="ready", can_next=False))
        self.window._records_loaded([record], None)
        self.window.table.selectRow(0)
        self.window._retake()
        self.pump()
        self.assertEqual(self.window.navigation.currentRow(), 0)
        self.assertEqual(self.panel.class_id, self.class_id)
        self.assertEqual(self.store.records.get(record["attempt_id"])["review_status"], "retake")
        self.assertIsNone(self.window.quad.controller)

    def test_reopen_selection_skips_already_completed_student(self):
        self.finish("001")
        self.window._apply_state(dict(attempt=None, phase="ready", can_next=False))
        self.window.settings["single_class_id"] = self.class_id
        self.panel.load_settings()
        self.pump()
        self.assertEqual(self.window.student_id.text(), "002")

    def test_manual_history_retake_exits_class_without_losing_retry_link(self):
        self.select()
        record = dict(
            attempt_id="manual-old",
            finished_at="2026-11-09",
            exercise="situp",
            student_id="099",
            student_name="试测同学",
            count=3,
        )
        self.window._records_loaded([record], None)
        self.window.table.selectRow(0)
        self.window._retake()
        self.pump()
        self.assertEqual(self.panel.class_id, "")
        self.assertEqual(self.window.student_id.text(), "099")
        self.assertEqual(self.window.retry_of, "manual-old")
