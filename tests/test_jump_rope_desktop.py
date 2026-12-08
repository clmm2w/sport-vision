"""跳绳现场设置、计时展示及历史重测。"""

import gc
import os
from pathlib import Path
import tempfile
import time
import unittest

from sport_vision.storage.client_records import ClientRecords

os.environ.setdefault("QT_QPA_PLATFORM", "minimal" if os.name == "nt" else "offscreen")

try:
    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtWidgets import QApplication, QStyle, QStyleOptionComboBox

    from sport_vision.desktop.window import StationWindow

    QT_AVAILABLE = True
except ImportError:
    QT_AVAILABLE = False


class FakeController:
    def __init__(self, callback, **_kwargs):
        self.callback = callback
        self.commands = []

    def command(self, name, **kwargs):
        self.commands.append((name, kwargs))

    def close(self):
        self.callback("closed", None)


@unittest.skipUnless(QT_AVAILABLE, "未安装桌面组件")
class JumpRopeDesktopTests(unittest.TestCase):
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
        self.data_dir = Path(self.temp.name)
        self.window = StationWindow(self.data_dir, controller_factory=FakeController)
        self.window.show()
        self.pump(lambda: not self.window.jobs.busy)

    def tearDown(self):
        self.window.close()
        self.pump(lambda: not self.window.isVisible())
        self.window.deleteLater()
        self.app.processEvents()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        del self.window
        gc.collect()
        self.temp.cleanup()

    def pump(self, condition):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            self.app.processEvents()
            if condition():
                return
            time.sleep(0.005)
        self.fail("界面后台任务未在预期时间完成")

    def test_rope_setup_defaults_to_auto_and_can_be_corrected_until_countdown(self):
        window = self.window
        window.resize(window.minimumSize())
        self.app.processEvents()
        original_project_height = window.exercise.height()
        self.assertFalse(window.rope_facing.isVisible())
        self.assertFalse(window.rope_color.isVisible())
        window.exercise.setCurrentIndex(window.exercise.findData("jump_rope"))
        self.assertEqual(window.exercise.currentText(), "跳绳")
        self.assertEqual(
            window.controller.commands[-1], ("set_exercise", {"exercise": "jump_rope"})
        )
        window._apply_state(
            dict(
                initialized=True,
                connected=True,
                model_ready=True,
                phase="ready",
                exercise="jump_rope",
            )
        )
        self.app.processEvents()
        self.assertTrue(window.rope_facing.isVisible())
        self.assertTrue(window.rope_color.isVisible())
        self.assertGreaterEqual(window.exercise.height(), original_project_height)
        for selector in (window.rope_facing, window.rope_color):
            self.assertGreaterEqual(selector.height(), selector.minimumSizeHint().height())
        self.assertFalse(window.mark_bar.isVisible())
        self.assertIsNone(window.rope_facing.currentData())
        self.assertIsNone(window.rope_color.currentData())
        setup_widths = [field.width() for field in (window.rope_facing, window.rope_color)]
        self.assertTrue(window.prepare_button.isEnabled())
        window.prepare_button.click()
        command, values = window.controller.commands[-1]
        self.assertEqual(command, "prepare")
        self.assertIsNone(values["jump_rope_facing"])
        self.assertIsNone(values["jump_rope_hue"])

        prompt = "请侧身站稳，让绳体垂在身前"
        window._apply_state(
            dict(
                phase="waiting",
                attempt={"attempt_id": "one"},
                remaining=60,
                count=None,
                feedback=prompt,
                jump_rope_setup=dict(
                    facing=None,
                    rope_hue=None,
                    detected_facing=None,
                    detected_rope_hue=None,
                    editable=True,
                ),
            )
        )
        self.assertTrue(window.rope_facing.isEnabled())
        self.assertTrue(window.rope_color.isEnabled())
        self.assertTrue(window.feedback.wordWrap())
        self.assertEqual(window.feedback.text(), prompt)
        self.assertEqual(window.count_label.text(), "—")
        self.assertEqual(window.timer_label.text(), "01:00")
        window.rope_color.setCurrentIndex(window.rope_color.findData(60))
        self.assertEqual(
            window.controller.commands[-1],
            ("configure_jump_rope", {"facing": None, "rope_hue": 60}),
        )
        window.rope_facing.setCurrentIndex(window.rope_facing.findData("right"))
        self.assertEqual(
            window.controller.commands[-1],
            ("configure_jump_rope", {"facing": "right", "rope_hue": 60}),
        )

        sent_commands = len(window.controller.commands)
        window._apply_state(
            dict(
                phase="prep",
                remaining=3,
                jump_rope_setup=dict(
                    facing=None,
                    rope_hue=None,
                    detected_facing="right",
                    detected_rope_hue=60,
                    editable=False,
                ),
            )
        )
        self.assertFalse(window.rope_facing.isEnabled())
        self.assertFalse(window.rope_color.isEnabled())
        self.assertIsNone(window.rope_facing.currentData())
        self.assertIsNone(window.rope_color.currentData())
        self.assertEqual(window.rope_facing.currentText(), "自动：朝画面右侧")
        self.assertEqual(window.rope_color.currentText(), "自动：绿色")
        self.app.processEvents()
        for field, width in zip((window.rope_facing, window.rope_color), setup_widths):
            option = QStyleOptionComboBox()
            field.initStyleOption(option)
            text_area = field.style().subControlRect(
                QStyle.ComplexControl.CC_ComboBox,
                option,
                QStyle.SubControl.SC_ComboBoxEditField,
                field,
            )
            self.assertEqual(field.width(), width)
            self.assertGreaterEqual(
                text_area.width(), field.fontMetrics().horizontalAdvance(field.currentText())
            )
        self.assertEqual(len(window.controller.commands), sent_commands)
        self.assertEqual(window.count_label.text(), "—")
        self.assertEqual(window.timer_label.text(), "00:03")
        window._apply_state(dict(phase="running", count=8, remaining=49))
        self.assertEqual(window.count_label.text(), "8")
        self.assertEqual(window.timer_label.text(), "00:49")
        window._apply_state(dict(phase="ready", attempt=None, jump_rope_setup=None))
        self.assertTrue(window.rope_facing.isEnabled())
        self.assertTrue(window.rope_color.isEnabled())
        self.assertIsNone(window.rope_facing.currentData())
        self.assertIsNone(window.rope_color.currentData())

    def test_history_filter_display_and_retake_use_jump_rope(self):
        window = self.window
        store = ClientRecords(self.data_dir / "records.sqlite3")
        store.create_attempt("situp", "101", recording_enabled=False)
        attempt = store.create_attempt("jump_rope", "102", "李同学", recording_enabled=False)
        store.finish(
            attempt["attempt_id"],
            count=87,
            elapsed=60,
            started=True,
            end_reason="completed",
            review_reasons=[],
            video_path=None,
            video_error="",
            recording_enabled=False,
        )

        window.record_exercise.setCurrentIndex(window.record_exercise.findData("jump_rope"))
        window.date_to.setDate(window.date_to.date().addDays(1))
        self.assertEqual(window.record_exercise.currentText(), "跳绳")
        window.navigation.setCurrentRow(1)
        self.pump(lambda: not window.jobs.busy)
        self.assertEqual(window.table.rowCount(), 1)
        self.assertEqual(window.table.item(0, 3).text(), "跳绳")
        self.assertEqual(window.table.item(0, 4).text(), "87")

        window.table.selectRow(0)
        window.retake_record.click()
        self.assertEqual(window.navigation.currentRow(), 0)
        self.assertEqual(window.exercise.currentData(), "jump_rope")
        self.assertEqual(window.student_id.text(), "102")
        self.assertEqual(window.student_name.text(), "李同学")
        self.assertEqual(window.retry_of, attempt["attempt_id"])
