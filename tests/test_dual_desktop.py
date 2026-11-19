"""两人页面固定机位、同步模式互斥和本轮结束控件。"""

import gc
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "minimal" if os.name == "nt" else "offscreen")

try:
    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtWidgets import QApplication, QCheckBox, QDialog, QLineEdit, QWidget

    from sport_vision.desktop.quad import QuadDeviceDialog, QuadPanel, default_devices
    from sport_vision.desktop.window import StationWindow

    QT_AVAILABLE = True
except ImportError:
    QT_AVAILABLE = False


class FakeController:
    def __init__(self, callback, **options):
        self.callback, self.options = callback, options
        self.commands = []
        self.close_calls = 0

    def command(self, name, **kwargs):
        self.commands.append((name, kwargs))

    def close(self):
        self.close_calls += 1
        self.callback("closed", None)


@unittest.skipUnless(QT_AVAILABLE, "未安装桌面组件")
class DualDesktopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.owns_app = QApplication.instance() is None
        cls.app = QApplication.instance() or QApplication([])

    @classmethod
    def tearDownClass(cls):
        if cls.owns_app:
            import shiboken6

            QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
            gc.collect()
            shiboken6.delete(cls.app)
            cls.app = None

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.host = QWidget()
        self.host.data_dir = Path(self.temp.name)
        self.host.settings = {}
        self.host.state = {"initialized": True}
        self.host._attempt_id = None
        self.host._controller_closed = False
        self.host._save_settings = lambda: None
        self.host.speech_enabled = QCheckBox(self.host)
        self.host.speech_enabled.setChecked(True)
        self.host.recording_enabled = QCheckBox(self.host)
        self.host.recording_enabled.setChecked(True)
        self.host.recording_dir = QLineEdit(self.host)
        self.quad = QuadPanel(self.host, controller_factory=FakeController)
        self.dual = QuadPanel(self.host, controller_factory=FakeController, lanes=(0, 2))
        self.host.sync_panels = (self.quad, self.dual)
        for panel in self.host.sync_panels:
            panel.devices = default_devices()
            panel._passwords = ["测试密码"] * 4

    def tearDown(self):
        for panel in self.host.sync_panels:
            panel.shutdown()
        self.host.deleteLater()
        self.app.processEvents()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        del self.host
        gc.collect()
        self.temp.cleanup()

    def test_dual_uses_existing_first_and_third_devices_and_preserves_student_mapping(self):
        self.dual.devices[0]["enabled"] = False
        self.dual.devices[1]["host"] = ""
        self.dual.devices[2]["host"] = "192.168.21.33"
        self.dual.devices[3]["host"] = ""
        self.dual._connect()
        self.assertEqual(self.dual.controller.options["enabled_lanes"], (0, 2))
        name, options = self.dual.controller.commands[-1]
        self.assertEqual(name, "connect")
        lanes = options["lanes"]
        self.assertEqual([row["station_id"] for row in lanes], ["1", "3"])
        self.assertIn("192.168.11.81", lanes[0]["source"])
        self.assertIn("192.168.21.33", lanes[1]["source"])
        self.assertEqual([row["device_name"] for row in lanes], ["1号机位", "3号机位"])
        self.assertEqual(
            [card["widget"].isHidden() for card in self.dual.cards], [False, True, False, True]
        )
        self.dual.cards[0]["student_id"].setText("学生一")
        self.dual.cards[2]["student_id"].setText("学生三")
        self.dual._prepare()
        name, options = self.dual.controller.commands[-1]
        self.assertEqual(name, "prepare")
        self.assertEqual(options["students"][0]["student_id"], "学生一")
        self.assertEqual(options["students"][2]["student_id"], "学生三")
        self.assertTrue(options["speech_enabled"])
        self.assertTrue(options["recording_enabled"])

    def test_stop_is_available_during_preparation_and_running_only(self):
        for panel in self.host.sync_panels:
            panel._ensure_controller()
            self.assertEqual(panel.stop.text(), "结束本轮")
            for phase in ("prep", "waiting", "scheduled", "running"):
                panel._apply(dict(has_group=True, phase=phase))
                self.assertTrue(panel.stop.isEnabled())
                panel.stop.click()
                self.assertEqual(panel.controller.commands[-1], ("stop", {}))
            for phase in ("idle", "saving", "finished"):
                panel._apply(dict(has_group=True, phase=phase))
                self.assertFalse(panel.stop.isEnabled())
            for flag in ("resetting", "changing_group", "closing"):
                panel._apply(dict(has_group=True, phase="running", **{flag: True}))
                self.assertFalse(panel.stop.isEnabled())

    def test_dual_can_select_second_and_fourth_cameras_before_connecting(self):
        self.dual._ensure_controller()
        self.dual.lane_pickers[0].setCurrentIndex(1)
        self.dual.lane_pickers[1].setCurrentIndex(3)
        self.assertEqual(self.dual.lanes, (1, 3))
        self.assertEqual(self.dual.mode_name, "两人同步")
        self.assertEqual(self.host.settings["dual_lanes"], [1, 3])
        self.assertEqual(
            self.dual.controller.commands[-1], ("configure_lanes", {"enabled_lanes": (1, 3)})
        )
        self.assertEqual(
            [card["widget"].isHidden() for card in self.dual.cards], [True, False, True, False]
        )
        self.assertEqual(self.dual.addresses.text(), "192.168.11.82 / 192.168.11.84")
        self.assertEqual(self.dual.connect_button.text(), "连接 2、4 号机位")
        self.dual._apply(dict(configured_lanes=[1, 3]))
        self.assertFalse(self.dual._lane_change_pending)
        self.dual._connect()
        lanes = self.dual.controller.commands[-1][1]["lanes"]
        self.assertEqual([row["station_id"] for row in lanes], ["2", "4"])
        self.assertIn("192.168.11.82", lanes[0]["source"])
        self.assertIn("192.168.11.84", lanes[1]["source"])
        self.assertTrue(all(not picker.isEnabled() for picker in self.dual.lane_pickers))

    def test_dual_rejects_duplicate_cameras_and_locks_selection_during_a_round(self):
        self.dual.lane_pickers[0].setCurrentIndex(2)
        self.assertEqual(self.dual.lanes, (0, 2))
        self.assertIn("不同", self.dual.feedback.text())
        self.assertEqual([picker.currentData() for picker in self.dual.lane_pickers], [0, 2])
        for state in (
            dict(has_group=True, phase="prep"),
            dict(has_group=True, phase="running"),
            dict(has_group=True, phase="saving"),
            dict(changing_group=True),
            dict(closing=True),
            dict(lanes=[dict(connected=True)]),
        ):
            self.dual._apply(state)
            self.assertTrue(all(not picker.isEnabled() for picker in self.dual.lane_pickers))
            self.dual.lane_pickers[0].setCurrentIndex(1)
            self.assertEqual(self.dual.lanes, (0, 2))
        self.dual._apply({})
        self.assertTrue(all(picker.isEnabled() for picker in self.dual.lane_pickers))

    def test_dual_restores_valid_saved_lanes_and_ignores_invalid_values(self):
        class Jobs:
            @staticmethod
            def submit(_work, _done):
                pass

        self.host.jobs = Jobs()
        self.host.settings["dual_lanes"] = [1, 3]
        self.dual.load_settings()
        self.assertEqual(self.dual.lanes, (1, 3))
        self.assertEqual([picker.currentData() for picker in self.dual.lane_pickers], [1, 3])
        for invalid in ([1, 1], [1], [1, 4], [True, 3], "13"):
            self.host.settings["dual_lanes"] = invalid
            self.dual.load_settings()
            self.assertEqual(self.dual.lanes, (1, 3))

    def test_preparation_does_not_show_a_false_countdown(self):
        for panel in self.host.sync_panels:
            for phase in ("prep", "waiting"):
                panel._apply(dict(has_group=True, phase=phase, remaining=5))
                self.assertEqual(panel.clock.text(), "准备中")
            for remaining in (5, 4, 3, 2, 1):
                panel._apply(dict(has_group=True, phase="scheduled", remaining=remaining))
                self.assertEqual(panel.clock.text(), str(remaining))
            panel._apply(dict(has_group=True, phase="running", remaining=60))
            self.assertEqual(panel.clock.text(), "01:00")

    def test_sync_modes_cannot_connect_over_each_other(self):
        for current, other in ((self.dual, self.quad), (self.quad, self.dual)):
            for state in ({"lanes": [{"connected": True}]}, {"has_group": True}):
                other._apply(state)
                current._connect()
                self.assertIsNone(current.controller)
                self.assertIn(other.mode_name, current.feedback.text())
                other._apply({})
        self.dual._connect()
        self.assertTrue(self.dual._connecting)
        self.quad._connect()
        self.assertIsNone(self.quad.controller)
        self.assertIn("两人同步", self.quad.feedback.text())

    def test_sync_modes_require_the_single_camera_to_disconnect_first(self):
        for panel in self.host.sync_panels:
            for state in ({"source_open": True}, {"connected": True}, {"phase": "connecting"}):
                self.host.state = dict(initialized=True, **state)
                panel._connect()
                self.assertIsNone(panel.controller)
                self.assertIn("断开单人", panel.feedback.text())
            self.host.state = {"initialized": True}
            self.host._attempt_id = "本轮"
            panel._connect()
            self.assertIsNone(panel.controller)
            self.host._attempt_id = None

    def test_config_changes_update_both_modes_without_persisting_passwords(self):
        class Jobs:
            @staticmethod
            def submit(_work, _done):
                pass

        self.host.jobs = Jobs()

        def accept(dialog):
            dialog.fields[2]["host"].setText("192.168.22.83")
            dialog.fields[2]["password"].setText("本次密码")
            return QDialog.Accepted

        with patch.object(QuadDeviceDialog, "exec", accept):
            self.quad._configure()
        self.assertEqual(self.dual.devices[2]["host"], "192.168.22.83")
        self.assertEqual(self.dual._passwords[2], "本次密码")
        self.assertEqual(self.dual.addresses.text(), "192.168.11.81 / 192.168.22.83")
        self.assertNotIn("本次密码", str(self.host.settings))

    def test_single_connection_request_blocks_sync_before_its_first_state(self):
        self.host._connecting = True
        for panel in self.host.sync_panels:
            panel._connect()
            self.assertIsNone(panel.controller)
            self.assertIn("断开单人", panel.feedback.text())

    def test_closed_panel_rebuilds_without_reopening_during_host_shutdown(self):
        started = []
        self.host._sync_started = started.append
        self.dual._ensure_controller()
        previous = self.dual.controller
        self.dual._apply(dict(closing=True, has_group=True))
        self.dual.shutdown()
        self.assertTrue(self.dual._closed)
        self.host._closing = True
        self.dual._ensure_controller()
        self.assertIs(self.dual.controller, previous)
        self.host._closing = False
        self.dual._ensure_controller()
        self.assertIsNot(self.dual.controller, previous)
        self.assertFalse(self.dual._closed)
        self.assertFalse(self.dual.busy)
        self.assertFalse(self.dual.state.get("closing"))
        self.assertTrue(self.dual.timer.isActive())
        self.assertEqual(started, [self.dual, self.dual])
        self.dual._connect()
        self.assertEqual(self.dual.controller.commands[-1][0], "connect")


class DelayedController(FakeController):
    def close(self):
        self.close_calls += 1


@unittest.skipUnless(QT_AVAILABLE, "未安装桌面组件")
class DualWindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.owns_app = QApplication.instance() is None
        cls.app = QApplication.instance() or QApplication([])

    @classmethod
    def tearDownClass(cls):
        if cls.owns_app:
            import shiboken6

            QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
            gc.collect()
            shiboken6.delete(cls.app)
            cls.app = None

    def pump(self, condition):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            self.app.processEvents()
            if condition():
                return
            time.sleep(0.005)
        self.fail("界面后台任务未在预期时间完成")

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.window = StationWindow(Path(self.temp.name), controller_factory=FakeController)
        self.window.dual._factory = DelayedController
        self.window.dual._ensure_controller()
        self.window.show()
        self.pump(lambda: not self.window.jobs.busy)

    def tearDown(self):
        self.window.dual._event("closed", None)
        self.window.close()
        self.pump(lambda: not self.window.isVisible())
        self.window.deleteLater()
        self.app.processEvents()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        del self.window
        gc.collect()
        self.temp.cleanup()

    def test_closing_waits_for_dual_before_releasing_the_single_controller(self):
        self.window.close()
        self.app.processEvents()
        self.assertTrue(self.window._quad_closed)
        self.assertFalse(self.window._dual_closed)
        self.assertEqual(self.window.dual.controller.close_calls, 1)
        self.assertEqual(self.window.controller.close_calls, 0)
        self.assertTrue(self.window.isVisible())
        self.window.dual._event("closed", None)
        self.pump(lambda: not self.window.isVisible())
        self.assertEqual(self.window.controller.close_calls, 1)

    def test_dual_save_failure_restores_the_window_and_selects_dual(self):
        self.window.close()
        self.app.processEvents()
        message = "成绩尚未保存，请重试保存后关闭。"
        self.window.dual._event("close_rejected", message)
        self.assertFalse(self.window._closing)
        self.assertTrue(self.window.isVisible())
        self.assertTrue(self.window.centralWidget().isEnabled())
        self.assertEqual(self.window.pages.currentWidget(), self.window.dual)
        self.assertEqual(self.window.dual.feedback.text(), message)
        self.assertEqual(self.window.controller.close_calls, 0)

    def test_closed_quad_reopens_after_dual_rejects_shutdown_and_close_waits_again(self):
        self.window.quad._factory = FakeController
        self.window.quad._ensure_controller()
        previous = self.window.quad.controller
        self.window.close()
        self.app.processEvents()
        self.assertTrue(self.window.quad._closed)
        self.window.dual._event("close_rejected", "成绩尚未保存，请重试保存后关闭。")
        self.window.navigation.setCurrentRow(self.window.pages.indexOf(self.window.quad))
        self.app.processEvents()
        self.assertIsNot(self.window.quad.controller, previous)
        self.assertFalse(self.window.quad._closed)
        self.assertFalse(self.window._quad_closed)
        self.assertTrue(self.window.quad.timer.isActive())
        self.window.close()
        self.app.processEvents()
        self.assertEqual(self.window.controller.close_calls, 0)
        self.window.dual._event("closed", None)
        self.pump(lambda: not self.window.isVisible())
        self.assertEqual(self.window.controller.close_calls, 1)

    def test_unused_sync_page_resets_its_closed_flag_after_rejected_shutdown(self):
        self.assertIsNone(self.window.quad.controller)
        self.window.close()
        self.app.processEvents()
        self.assertTrue(self.window._quad_closed)
        self.window.dual._event("close_rejected", "成绩尚未保存，请重试保存后关闭。")
        self.window.quad._factory = FakeController
        self.window.navigation.setCurrentRow(self.window.pages.indexOf(self.window.quad))
        self.app.processEvents()
        self.assertIsNotNone(self.window.quad.controller)
        self.assertFalse(self.window._quad_closed)

    def test_single_connect_blocks_dual_while_waiting_for_the_first_state(self):
        self.window.state.update(initialized=True, phase="idle")
        self.window.source_kind.setCurrentIndex(self.window.source_kind.findData("usb"))
        self.window._connect()
        self.assertTrue(self.window._connecting)
        self.window.dual._connect()
        self.assertFalse(any(name == "connect" for name, _ in self.window.dual.controller.commands))
        self.assertIn("断开单人", self.window.dual.feedback.text())


if __name__ == "__main__":
    unittest.main()
