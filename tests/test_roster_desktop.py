"""班级名单与四机位连续换组的桌面边界验证。"""

import gc
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "minimal" if os.name == "nt" else "offscreen")

try:
    from PySide6.QtCore import QCoreApplication, QDir, QEvent
    from PySide6.QtWidgets import (
        QApplication,
        QCheckBox,
        QDialog,
        QFileDialog,
        QFileSystemModel,
        QLineEdit,
        QWidget,
    )

    from sport_vision.desktop.quad import QuadPanel
    from sport_vision.desktop.roster import RosterDialog, RosterImportDialog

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
class RosterDesktopTests(unittest.TestCase):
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

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.host = QWidget()
        self.host.data_dir = Path(self.temp.name)
        self.host.settings = {}
        self.host._save_settings = lambda: None
        self.host._attempt_id = None
        self.host._controller_closed = False
        self.host.state = {"initialized": True}
        self.host.speech_enabled = QCheckBox()
        self.host.recording_enabled = QCheckBox()
        self.host.recording_dir = QLineEdit(self.temp.name)
        self.panel = QuadPanel(self.host, controller_factory=Controller)

    def tearDown(self):
        self.panel.shutdown()
        self.host.close()
        self.host.deleteLater()
        self.host.speech_enabled.deleteLater()
        self.host.recording_enabled.deleteLater()
        self.host.recording_dir.deleteLater()
        self.app.processEvents()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        self.temp.cleanup()

    @staticmethod
    def roster():
        return {
            "class_id": "class-one",
            "class_name": "七年级一班",
            "total": 6,
            "completed": 4,
            "pending": 2,
            "retake": 0,
            "students": [
                {"student_id": "005", "student_name": "张五", "status": "waiting"},
                {"student_id": "006", "student_name": "李六", "status": "retake"},
            ],
        }

    def state(self, **kwargs):
        students = [
            {"student_id": "005", "student_name": "张五", "station_id": "1"},
            {"student_id": "006", "student_name": "李六", "station_id": "2"},
        ]
        return dict(
            class_roster=self.roster(),
            assigned_students=students,
            lanes=[{"active": True}, {"active": True}, {"active": False}, {"active": False}],
            **kwargs,
        )

    def test_tail_group_fills_only_real_students_and_locks_identity(self):
        self.panel._apply(self.state(can_prepare=True))
        self.assertEqual(self.panel.cards[0]["student_id"].text(), "005")
        self.assertEqual(self.panel.cards[1]["student_name"].text(), "李六")
        for card in self.panel.cards:
            self.assertFalse(card["student_id"].isEnabled())
        for card in self.panel.cards[2:]:
            self.assertEqual(card["student_id"].text(), "")
            self.assertEqual(card["message"].text(), "本组空位")
            self.assertFalse(card["review"].isEnabled())
        self.assertTrue(self.panel.prepare.isEnabled())
        self.assertIn("4/6", self.panel.class_progress.text())

    def test_group_lock_and_next_require_saved_result_disposition(self):
        state = self.state(has_group=True, phase="finished", can_next=True)
        self.panel._apply(state)
        self.assertFalse(self.panel.class_picker.isEnabled())
        self.assertFalse(self.panel.import_roster.isEnabled())
        self.assertFalse(self.panel.next.isEnabled())
        self.panel._defer()
        self.assertTrue(self.panel.next.isEnabled())
        self.panel._apply(dict(state, can_next=False))
        self.assertFalse(self.panel.next.isEnabled())

    def test_next_state_loads_students_and_does_not_start_automatically(self):
        self.panel._ensure_controller()
        self.panel._apply(self.state(has_group=True, phase="finished", can_next=True))
        self.panel._defer()
        self.panel._next()
        self.assertEqual(self.panel.controller.commands, [("next", {})])
        self.panel._event("state", self.state(has_group=False, phase="idle", can_prepare=True))
        self.assertEqual(self.panel.cards[0]["student_id"].text(), "005")
        self.assertFalse(self.panel.next.isEnabled())
        self.assertEqual(len(self.panel.controller.commands), 1)

    def test_saved_class_restores_and_manual_mode_clears_assignment(self):
        self.host.settings["quad_class_id"] = "class-one"
        self.panel._ensure_controller()
        self.panel._event("classes", [self.roster()])
        self.assertEqual(
            self.panel.controller.commands[-1], ("select_class", {"class_id": "class-one"})
        )
        self.panel._apply(self.state())
        self.assertEqual(self.panel.class_picker.currentData(), "class-one")
        self.panel._apply({"assigned_students": None})
        self.assertEqual(self.panel.cards[0]["student_id"].text(), "")
        self.assertTrue(self.panel.cards[0]["student_id"].isEnabled())
        self.assertEqual(self.host.settings["quad_class_id"], "")

    def test_class_restores_when_settings_arrive_after_initial_class_list(self):
        self.panel._ensure_controller()
        self.panel._event("classes", [self.roster()])
        self.assertEqual(self.panel.controller.commands, [])
        self.host.settings["quad_class_id"] = "class-one"
        self.panel._event("classes", [self.roster()])
        self.assertEqual(
            self.panel.controller.commands, [("select_class", {"class_id": "class-one"})]
        )

    def test_changing_group_locks_class_and_reset_until_all_stations_clear(self):
        self.panel._ensure_controller()
        self.panel._apply(self.state(has_group=False, changing_group=True))
        self.assertTrue(self.panel.busy)
        self.assertFalse(self.panel.class_picker.isEnabled())
        self.assertFalse(self.panel.import_roster.isEnabled())
        self.assertFalse(self.panel.reset.isEnabled())

    def test_complete_class_cannot_create_empty_group(self):
        roster = dict(self.roster(), completed=6, pending=0)
        state = self.state(can_prepare=True)
        state.update(class_roster=roster, assigned_students=[], lanes=[{"active": False}] * 4)
        self.panel._apply(state)
        self.assertFalse(self.panel.prepare.isEnabled())
        self.assertEqual(self.panel.cards[0]["message"].text(), "全班测试已完成")

    def test_progress_separates_waiting_testing_and_pending_review(self):
        state = self.state()
        state["class_roster"].update(waiting=1, pending=2, testing=1, confirmed=2)
        self.panel._apply(state)
        progress = self.panel.class_progress.text()
        self.assertIn("待测 1 人", progress)
        self.assertIn("测试中 1 人", progress)
        self.assertIn("待复核 2 人", progress)

    def test_import_stays_locked_until_background_completion_and_retains_error(self):
        self.panel._ensure_controller()
        self.panel._importing = True
        self.panel._event("state", {})
        self.assertFalse(self.panel.import_roster.isEnabled())
        self.panel._event("error", "第 3 行学生编号重复。")
        self.assertTrue(self.panel._importing)
        self.panel._event("roster_done", None)
        self.assertTrue(self.panel.import_roster.isEnabled())
        self.assertIn("重复", self.panel.feedback.text())

    def test_import_filter_matches_csv_files(self):
        with patch(
            "sport_vision.desktop.quad.QFileDialog.getOpenFileName", return_value=("", "")
        ) as choose:
            self.panel._import_roster()
        pattern = choose.call_args.args[3]
        dialog = QFileDialog(self.panel, "选择班级名单", self.temp.name, pattern)
        dialog.setOption(QFileDialog.DontUseNativeDialog, True)
        filters = dialog.findChild(QFileSystemModel).nameFilters()
        self.assertTrue(QDir.match(filters, "class-roster-template.csv"))
        self.assertTrue(QDir.match(filters, "七年级一班.csv"))
        self.assertFalse(QDir.match(filters, "名单.xlsx"))
        dialog.deleteLater()

    def test_import_requires_initialized_application_owner(self):
        for state, closed in (({}, False), ({"initialized": True}, True)):
            with self.subTest(state=state, closed=closed):
                self.host.state = state
                self.host._controller_closed = closed
                with patch("sport_vision.desktop.quad.QFileDialog.getOpenFileName") as choose:
                    self.panel._import_roster()
                    self.assertFalse(choose.called)
                self.assertIn("尚未就绪", self.panel.feedback.text())

    def test_roster_dialog_displays_chinese_status_and_preserves_identifier(self):
        dialog = RosterDialog(self.roster(), self.panel)
        self.assertEqual(dialog.table.item(0, 1).text(), "005")
        with patch(
            "sport_vision.desktop.roster.ui_text.status_name", return_value="待测"
        ) as status:
            another = RosterDialog(self.roster(), self.panel)
        self.assertEqual(status.call_args_list[0].args, ("roster_waiting",))
        self.assertEqual(another.table.item(0, 3).text(), "待测")
        self.assertEqual(dialog.table.item(1, 3).text(), "需要重测")
        dialog.deleteLater()
        another.deleteLater()

    def test_import_dialog_uses_filename_and_requires_class_name(self):
        dialog = RosterImportDialog("C:/名单/七年级一班.csv", self.panel)
        self.assertEqual(dialog.class_name.text(), "七年级一班")
        dialog.class_name.clear()
        dialog._accept()
        self.assertEqual(dialog.result(), QDialog.Rejected)
        self.assertIn("班级名称", dialog.message.text())
        dialog.class_name.setText("七年级一班")
        dialog._accept()
        self.assertEqual(dialog.result(), QDialog.Accepted)
        dialog.deleteLater()
