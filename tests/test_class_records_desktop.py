"""历史记录的班级筛选与班级重测路径。"""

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
    from PySide6.QtWidgets import QApplication

    from sport_vision.desktop.window import StationWindow

    QT_AVAILABLE = True
except ImportError:
    QT_AVAILABLE = False


class Controller:
    def __init__(self, callback, **_kwargs):
        self.callback = callback
        self.commands = []

    def command(self, name, **kwargs):
        self.commands.append((name, kwargs))

    def close(self):
        self.callback("closed", None)


@unittest.skipUnless(QT_AVAILABLE, "未安装桌面组件")
class ClassRecordsDesktopTests(unittest.TestCase):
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

    def pump(self, condition, timeout=3):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.app.processEvents()
            if condition():
                return
            time.sleep(0.005)
        self.fail("界面后台任务未在预期时间完成")

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.window = StationWindow(Path(self.temp.name), controller_factory=Controller)
        self.window.quad._factory = Controller
        self.window.show()
        self.pump(lambda: not self.window.jobs.busy)

    def tearDown(self):
        self.window.close()
        self.pump(lambda: not self.window.isVisible())
        self.window.deleteLater()
        self.app.processEvents()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        self.temp.cleanup()

    @staticmethod
    def record():
        return {
            "attempt_id": "attempt-one",
            "class_id": "class-one",
            "class_name": "七年级一班",
            "group_id": "group-one",
            "student_id": "001",
            "student_name": "张小明",
            "exercise": "situp",
            "finished_at": "2026-11-09T10:01:00+08:00",
            "count": 20,
        }

    def select_record(self, record):
        self.window._records_loaded([record], None)
        self.window.table.selectRow(0)

    def test_class_filter_is_optional_and_preserves_other_filters(self):
        self.assertNotIn("class_id", self.window._filters())
        self.window.record_class.addItem("七年级一班", "class-one")
        self.window.record_class.setCurrentIndex(1)
        self.window.record_query.setText(" 001 ")
        filters = self.window._filters()
        self.assertEqual(filters["class_id"], "class-one")
        self.assertEqual(filters["query"], "001")
        self.assertIn("date_from", filters)
        self.assertIn("date_to", filters)
        self.window.record_class.setCurrentIndex(0)
        self.assertNotIn("class_id", self.window._filters())

    def test_table_adds_class_column_and_legacy_rows_stay_readable(self):
        self.select_record(self.record())
        column = self.window.table.columnCount() - 1
        self.assertEqual(self.window.table.horizontalHeaderItem(column).text(), "班级")
        self.assertEqual(self.window.table.item(0, column).text(), "七年级一班")
        self.assertEqual(self.window.table.item(0, 1).text(), "001")
        legacy = dict(self.record())
        legacy.pop("class_id")
        legacy.pop("class_name")
        self.window._records_loaded([legacy], None)
        self.assertEqual(self.window.table.item(0, column).text(), "")

    def test_class_retake_queues_latest_attempt_and_selects_quad_class(self):
        self.select_record(self.record())
        with patch(
            "sport_vision.storage.class_roster.ClassRoster.request_retake", return_value={}
        ) as retake:
            self.window._retake()
            self.pump(lambda: self.window.navigation.currentRow() == 3)
            retake.assert_called_once_with("attempt-one")
        commands = self.window.quad.controller.commands
        self.assertEqual(commands[0], ("select_class", {"class_id": "class-one"}))
        self.assertIn(("list_classes", {}), commands)
        self.assertIsNone(self.window.retry_of)
        self.assertEqual(self.window.student_id.text(), "")
        self.assertEqual(self.window.controller.commands, [])

    def test_class_retake_failure_keeps_history_and_does_not_open_single_test(self):
        self.select_record(self.record())
        with patch(
            "sport_vision.storage.class_roster.ClassRoster.request_retake",
            side_effect=ValueError("保存失败"),
        ):
            self.window._retake()
            self.pump(lambda: not self.window.jobs.busy)
        self.assertIn("重测安排保存失败", self.window.record_message.text())
        self.assertIsNone(self.window.retry_of)
        self.assertIsNone(self.window.quad.controller)
        self.assertTrue(self.window.retake_record.isEnabled())

    def test_active_quad_group_blocks_retake_reassignment(self):
        self.select_record(self.record())
        self.window.quad.state = {"has_group": True}
        with patch("sport_vision.storage.class_roster.ClassRoster.request_retake") as retake:
            self.window._retake()
            self.assertFalse(retake.called)
        self.assertIn("本组结果", self.window.record_message.text())
        self.window.quad.state = {}
