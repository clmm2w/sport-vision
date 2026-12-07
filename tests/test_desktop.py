"""无真实摄像头的桌面交互与后台边界验证。"""

import os
import gc
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

# 测试不需要真实显示器，字体可见性另用 Windows 原生渲染截图核验。
os.environ.setdefault("QT_QPA_PLATFORM", "minimal" if os.name == "nt" else "offscreen")

try:
    import numpy as np
    from PySide6.QtCore import QCoreApplication, QEvent, QPoint, QPointF, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QCheckBox, QDialog, QLineEdit

    from sport_vision.desktop.playback import PlaybackWidget
    from sport_vision.desktop.widgets import VideoPreview, video_rect
    from sport_vision.desktop.window import ReviewDialog, StationWindow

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
class DesktopTests(unittest.TestCase):
    def test_disabled_camera_fields_are_not_validated_or_connected(self):
        from sport_vision.desktop.quad import QuadDeviceDialog, default_devices

        devices = default_devices()
        for row in devices[2:]:
            row.update(enabled=False, host="")
        dialog = QuadDeviceDialog(devices, ["测试密码"] * 4, self.window)
        dialog._accept()
        self.assertEqual(dialog.result(), QDialog.Accepted)
        self.window.state = {"initialized": True}
        panel = self.window.quad
        panel.devices = devices
        panel._passwords = ["测试密码"] * 4
        panel._factory = FakeController
        panel._connect()
        commands = [value for name, value in panel.controller.commands if name == "connect"]
        self.assertEqual([row["station_id"] for row in commands[0]["lanes"]], ["1", "2"])
        panel._apply(
            {"lanes": [{"connected": i < 2, "enabled": i < 2, "active": i < 2} for i in range(4)]}
        )
        self.assertFalse(panel._connecting)
        self.assertTrue(panel.configure.isEnabled())
        self.assertEqual(panel.cards[2]["message"].text(), "未启用")
        self.assertFalse(panel.cards[2]["student_id"].isEnabled())
        for fields in dialog.fields:
            fields["enabled"].setChecked(False)
        dialog.reject()
        dialog._accept()
        self.assertNotEqual(dialog.result(), QDialog.Accepted)
        self.assertIn("至少", dialog.message.text())
        dialog.deleteLater()

    @classmethod
    def setUpClass(cls):
        cls.owns_app = QApplication.instance() is None
        cls.app = QApplication.instance() or QApplication([])

    @classmethod
    def tearDownClass(cls):
        # 显式销毁自己创建的 QApplication，避免解释器清理顺序晚于 Qt 字体资源。
        if cls.owns_app:
            import shiboken6

            cls.app.closeAllWindows()
            cls.app.processEvents()
            QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
            gc.collect()
            shiboken6.delete(cls.app)
            cls.app = None

    def pump(self, condition=lambda: True, timeout=3):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.app.processEvents()
            if condition():
                return
            time.sleep(0.005)
        self.fail("界面后台任务未在预期时间完成")

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.window = StationWindow(Path(self.temp.name), controller_factory=FakeController)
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

    def test_long_jump_uses_the_desktop_data_directory_from_its_sidebar_entry(self):
        navigation = self.window.navigation
        row = next(i for i in range(navigation.count()) if navigation.item(i).text() == "立定跳远")
        navigation.setCurrentRow(row)
        with patch("sport_vision.desktop.long_jump.LongJumpReviewDialog") as dialog:
            self.window._open_long_jump()
        dialog.assert_called_once_with(
            self.window, output=Path(self.temp.name) / "long-jump-reviews"
        )
        dialog.return_value.exec.assert_called_once_with()

    def test_inputs_lock_through_pullup_and_require_teacher_disposition(self):
        record = {"attempt_id": "one", "count": 3}
        for phase in ("prep", "waiting", "awaiting_bar", "confirming", "running", "saving"):
            self.window._apply_state(
                {
                    "phase": phase,
                    "connected": True,
                    "attempt": record,
                    "model_ready": True,
                    "count": 3,
                }
            )
            self.assertFalse(self.window.student_id.isEnabled(), phase)
            self.assertFalse(self.window.exercise.isEnabled(), phase)
            self.assertFalse(self.window.device_form.isEnabled(), phase)
            self.assertEqual(self.window.stop_button.isEnabled(), phase != "saving")
        self.window._apply_state({"phase": "finished", "record_status": "saved", "can_next": True})
        self.assertFalse(self.window.next_button.isEnabled())
        self.window._defer()
        self.assertTrue(self.window.next_button.isEnabled())
        self.window._apply_state({"can_next": False})
        self.assertFalse(self.window.next_button.isEnabled())
        self.window._apply_state({"phase": "ready", "attempt": None, "can_next": False})
        self.assertTrue(self.window.student_id.isEnabled())
        self.assertIsNone(self.window._attempt_id)
        self.assertFalse(self.window._disposition)

    def test_frame_mailbox_and_cross_thread_events(self):
        delivered_threads = []
        original = self.window._apply_state

        def apply(state):
            delivered_threads.append(threading.get_ident())
            original(state)

        self.window._apply_state = apply
        last = np.full((120, 160, 3), 121, dtype=np.uint8)

        def emit():
            for value in range(100):
                self.window._receive("frame", np.full((120, 160, 3), value, dtype=np.uint8))
            self.window._receive("frame", last)
            self.window._receive("state", {"phase": "ready", "count": 9})

        thread = threading.Thread(target=emit)
        thread.start()
        thread.join()
        self.assertIs(self.window._latest_frame, last)
        self.pump(lambda: bool(delivered_threads))
        self.assertTrue(all(item == threading.main_thread().ident for item in delivered_threads))
        self.assertEqual(self.window.count_label.text(), "9")
        self.window._show_latest_frame()
        self.assertIsNone(self.window._latest_frame)
        self.assertEqual(self.window.preview.image.width(), 160)

    def test_letterbox_bar_mapping_and_cancel(self):
        preview = VideoPreview()
        preview.resize(1000, 800)
        preview.set_frame(np.zeros((1080, 1920, 3), dtype=np.uint8))
        area = video_rect(1000, 800, 1920, 1080)
        self.assertIsNone(preview.image_point(QPointF(20, 20)))
        center = preview.image_point(area.center())
        self.assertAlmostEqual(center.x(), 960)
        self.assertAlmostEqual(center.y(), 540)
        chosen = []
        preview.line_selected.connect(chosen.append)
        preview.start_calibration()
        QTest.mouseClick(preview, Qt.LeftButton, pos=QPoint(250, 400))
        QTest.mouseClick(preview, Qt.LeftButton, pos=QPoint(750, 400))
        self.assertEqual(len(chosen), 1)
        self.assertAlmostEqual(chosen[0][0], 480)
        self.assertAlmostEqual(chosen[0][2], 1440)
        preview.bar_line = chosen[0]
        preview.start_calibration()
        QTest.mouseClick(preview, Qt.LeftButton, pos=QPoint(350, 400))
        preview.cancel_calibration()
        self.assertEqual(preview.bar_line, chosen[0])
        self.assertEqual(preview.points, [])
        preview.close()
        preview.deleteLater()

    def test_letterbox_region_drag_maps_to_original_pixels(self):
        preview = VideoPreview()
        preview.resize(1000, 1000)
        preview.set_frame(np.zeros((1080, 1920, 3), dtype=np.uint8))
        chosen = []
        preview.region_selected.connect(chosen.append)
        preview.start_calibration("region")
        QTest.mousePress(preview, Qt.LeftButton, pos=QPoint(750, 650))
        QTest.mouseMove(preview, pos=QPoint(250, 350))
        QTest.mouseRelease(preview, Qt.LeftButton, pos=QPoint(250, 350))
        self.assertEqual(len(chosen), 1)
        for actual, expected in zip(chosen[0], (480, 252, 1440, 828)):
            self.assertAlmostEqual(actual, expected)
        preview.test_region = chosen[0]
        preview.start_calibration("region")
        QTest.mousePress(preview, Qt.LeftButton, pos=QPoint(250, 350))
        preview.cancel_calibration()
        QTest.mouseRelease(preview, Qt.LeftButton, pos=QPoint(750, 650))
        self.assertEqual(len(chosen), 1)
        self.assertEqual(preview.test_region, chosen[0])
        preview.close()
        preview.deleteLater()

    def test_review_requires_reason_and_rejects_unstarted_score(self):
        dialog = ReviewDialog({"attempt_id": "one", "count": 3})
        dialog.count.setValue(4)
        dialog._accept()
        self.assertEqual(dialog.result(), QDialog.Rejected)
        self.assertIn("原因", dialog.message.text())
        dialog.note.setPlainText("回看录像补计一次")
        dialog._accept()
        self.assertEqual(dialog.result(), QDialog.Accepted)
        self.assertEqual(dialog.values()["count"], 4)
        unstarted = ReviewDialog({"count": None})
        self.assertEqual(unstarted.decision.currentData(), "retake")
        unstarted.decision.setCurrentIndex(0)
        unstarted._accept()
        self.assertIn("未正式开测", unstarted.message.text())
        unstarted.count.setValue(0)
        unstarted.note.setPlainText("未开测不能人为补出零次")
        unstarted._accept()
        self.assertEqual(unstarted.result(), QDialog.Rejected)
        unstarted.count.setValue(-1)
        unstarted.decision.setCurrentIndex(1)
        unstarted._accept()
        self.assertEqual(unstarted.result(), QDialog.Accepted)
        dialog.deleteLater()
        unstarted.deleteLater()

    def test_chinese_long_prompt_wraps_and_custom_data_directory_is_used(self):
        self.window.feedback.setText(
            "摄像头连接已中断，请检查网络连接，已保留本轮确认次数，请重新测试。" * 4
        )
        self.assertTrue(self.window.feedback.wordWrap())
        self.assertGreater(self.window.feedback.heightForWidth(250), 40)
        self.assertEqual(Path(self.window.recording_dir.text()), Path(self.temp.name) / "attempts")

    def test_database_query_runs_off_gui_thread(self):
        threads = []
        completion_threads = []
        original = self.window._records_loaded

        def loaded(value, error):
            completion_threads.append(threading.get_ident())
            original(value, error)

        self.window._records_loaded = loaded

        def query(*_args, **_kwargs):
            threads.append(threading.get_ident())
            return [
                {
                    "attempt_id": "one",
                    "exercise": "situp",
                    "count": None,
                    "phase": "finished",
                    "review_status": "pending",
                }
            ]

        with patch.object(self.window, "_records_call", side_effect=query):
            self.window._query_records()
            self.pump(lambda: not self.window.jobs.busy)
        self.assertEqual(len(threads), 1)
        self.assertNotEqual(threads[0], threading.main_thread().ident)
        self.assertEqual(completion_threads, [threading.main_thread().ident])
        self.assertEqual(self.window.table.item(0, 4).text(), "—")
        self.assertEqual(self.window.table.item(0, 7).text(), "待人工确认")

    def test_rejected_close_unlocks_retry_and_does_not_cancel_on_old_state(self):
        self.window.controller.close = lambda: None
        self.window.close()
        self.assertTrue(self.window._closing)
        self.window._apply_state({"closing": False})
        self.assertTrue(self.window._closing)
        self.window._apply_state({"closing": True})
        self.window._event("error", "成绩尚未保存，请重试保存后再关闭。")
        self.window._apply_state({"closing": False, "record_status": "failed"})
        self.assertFalse(self.window._closing)
        self.assertTrue(self.window.centralWidget().isEnabled())
        self.assertFalse(self.window.close_timer.isActive())
        self.window.controller.close = lambda: self.window._receive("closed", None)

    def test_unexpected_controller_exit_closes_failed_window_and_task_thread(self):
        started = threading.Event()
        released = threading.Event()

        def finish_loading():
            started.set()
            released.wait(1)

        self.window.jobs.submit(finish_loading, lambda *_: None)
        self.assertTrue(started.wait(1))
        self.window._event("error", "这个数据目录已有客户端运行，请使用已打开的窗口。")
        with patch("sport_vision.desktop.window.QMessageBox.critical") as message:
            self.window._event("closed", None)
            message.assert_called_once()
            self.assertIn("已有客户端", message.call_args.args[2])
        self.assertFalse(self.window.centralWidget().isEnabled())
        self.assertTrue(self.window._closing)
        self.assertTrue(self.window.isVisible())
        released.set()
        self.pump(lambda: not self.window.isVisible())
        self.assertTrue(self.window.jobs.stopped)
        self.assertFalse(self.window.jobs.thread.is_alive())

    def test_calibration_pair_is_saved_only_after_controller_accepts(self):
        self.window.current_device_key = "camera-a"
        self.window._apply_state(
            {"exercise": "pullup", "width": 1920, "height": 1080, "stream_id": "stream-a"}
        )
        line = [100, 200, 1000, 200]
        region = [90, 100, 1100, 850]
        self.window._set_bar(line)
        self.assertIsNone(self.window._pending_calibration)
        self.window._set_test_region(region)
        self.assertEqual(self.window.settings["bar_lines"], {})
        self.assertEqual(self.window.settings["pullup_regions"], {})
        self.window._event("error", "横杠坐标无效")
        self.window._apply_state({"bar_line": None, "test_region": None})
        self.assertEqual(self.window.settings["bar_lines"], {})
        self.window._set_bar([1000, 200, 100, 200])
        self.window._set_test_region(region)
        self.window._apply_state({"bar_line": line})
        self.assertEqual(self.window.settings["bar_lines"], {})
        self.assertEqual(
            self.window.controller.commands[-1],
            (
                "set_bar",
                {
                    "line": line,
                    "region": region,
                    "frame_context": ("camera-a", "stream-a", 1920, 1080),
                },
            ),
        )
        self.window._apply_state({"bar_line": line, "test_region": region})
        key = "camera-a:1920x1080"
        self.assertEqual(self.window.settings["bar_lines"][key], line)
        self.assertEqual(self.window.settings["pullup_regions"][key], region)
        self.assertIsNone(self.window._pending_calibration)
        self.pump(lambda: not self.window.jobs.busy)
        saved = json.loads((Path(self.temp.name) / "settings.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["bar_lines"][key], line)
        self.assertEqual(saved["pullup_regions"][key], region)

    def test_reuse_saved_bar_then_reconfirm_pair_after_reconnect(self):
        self.window.current_device_key = "camera-a"
        line = [100, 200, 1000, 200]
        region = [90, 100, 1100, 850]
        self.window.settings["bar_lines"]["camera-a:1920x1080"] = line
        self.window._apply_state(
            {
                "exercise": "pullup",
                "phase": "ready",
                "connected": True,
                "model_ready": True,
                "bar_required": True,
                "width": 1920,
                "height": 1080,
                "stream_id": "stream-a",
            }
        )
        self.assertEqual(self.window.preview.bar_line, line)
        self.assertTrue(self.window.mark_region.isEnabled())
        self.assertFalse(self.window.prepare_button.isEnabled())
        self.assertFalse(self.window.confirm_bar.isVisible())
        self.window._set_test_region(region)
        self.assertEqual(self.window.controller.commands[-1][1]["line"], line)
        self.window._apply_state({"bar_line": line, "test_region": region, "bar_required": False})
        self.assertTrue(self.window.prepare_button.isEnabled())
        self.window._apply_state(
            {
                "stream_id": "stream-b",
                "bar_line": None,
                "test_region": None,
                "bar_required": True,
            }
        )
        self.assertEqual(self.window.preview.test_region, region)
        self.assertFalse(self.window.prepare_button.isEnabled())
        self.assertTrue(self.window.confirm_bar.isEnabled())
        self.window._confirm_bar()
        self.assertEqual(
            self.window.controller.commands[-1][1]["frame_context"],
            ("camera-a", "stream-b", 1920, 1080),
        )
        self.window._apply_state({"width": 1280, "height": 720})
        self.assertIsNone(self.window.preview.bar_line)
        self.assertIsNone(self.window.preview.test_region)
        self.assertIsNone(self.window._pending_calibration)
        self.assertFalse(self.window.confirm_bar.isVisible())

    def test_connection_remembers_non_sensitive_parameters(self):
        self.window.host.setText("192.168.1.9")
        self.window.username.setText("teacher")
        self.window.password.setText("camera-password")
        self.assertEqual(self.window.password.echoMode(), QLineEdit.Password)
        self.window.show_password.setChecked(True)
        self.assertEqual(self.window.password.echoMode(), QLineEdit.Normal)
        self.assertEqual(self.window.password.text(), "camera-password")
        self.window.show_password.setChecked(False)
        self.assertEqual(self.window.password.echoMode(), QLineEdit.Password)
        self.assertEqual(self.window.password.text(), "camera-password")
        self.window._connect()
        self.pump(lambda: not self.window.jobs.busy)
        import json

        settings = json.loads((Path(self.temp.name) / "settings.json").read_text(encoding="utf-8"))
        self.assertEqual(settings["last_connection"]["host"], "192.168.1.9")
        self.assertNotIn("password", settings["last_connection"])
        self.assertNotIn("camera-password", str(settings))
        self.window._event("error", "读取 rtsp://teacher:camera-password@192.168.1.9/stream 失败")
        self.assertNotIn("camera-password", self.window.feedback.text())

    def test_quad_defaults_password_visibility_and_distinct_cameras(self):
        from sport_vision.desktop.quad import QuadDeviceDialog, default_devices

        dialog = QuadDeviceDialog(default_devices(), ["test-password"] * 4, self.window)
        self.assertEqual(
            [row["host"].text() for row in dialog.fields],
            [f"192.168.11.{i}" for i in range(81, 85)],
        )
        self.assertTrue(
            all(row["password"].echoMode() == QLineEdit.Password for row in dialog.fields)
        )
        shows = [box for box in dialog.findChildren(QCheckBox) if box.text() == "显示密码"]
        shows[2].setChecked(True)
        self.assertEqual(dialog.fields[2]["password"].echoMode(), QLineEdit.Normal)
        self.assertEqual(dialog.fields[0]["password"].echoMode(), QLineEdit.Password)
        dialog.fields[3]["host"].setText("192.168.11.81")
        dialog._accept()
        self.assertIn("不同", dialog.message.text())
        dialog.deleteLater()

    def test_quad_locks_inputs_and_next_requires_review(self):
        panel = self.window.quad
        records = [dict(attempt_id=str(i), finished_at="now", count=i) for i in range(4)]
        lanes = [
            dict(attempt=row, count=row["count"], phase="finished", record_status="saved")
            for row in records
        ]
        panel._apply(dict(has_group=True, phase="running", lanes=lanes, remaining=37))
        self.assertEqual(panel.clock.text(), "00:37")
        self.assertFalse(panel.cards[0]["student_id"].isEnabled())
        self.assertFalse(panel.configure.isEnabled())
        panel._apply(
            dict(has_group=True, phase="finished", lanes=lanes, records=records, can_next=True)
        )
        self.assertFalse(panel.next.isEnabled())
        panel._defer()
        self.assertTrue(panel.next.isEnabled())
        self.assertTrue(all(card["review"].isEnabled() for card in panel.cards))
        panel._apply({})

    def test_quad_frame_mailbox_and_mode_exclusion(self):
        panel = self.window.quad
        frames = [np.full((80, 120, 3), i, np.uint8) for i in range(4)]
        for lane, frame in enumerate(frames):
            panel._receive("frame", (lane, frame))
            panel._receive("frame", (lane, frame.copy()))
        self.assertEqual(len(panel._frames), 4)
        panel._show_frames()
        self.assertEqual(panel._frames, {})
        panel._apply(dict(lanes=[dict(connected=True)] * 4))
        original = len(self.window.controller.commands)
        self.window._connect()
        self.assertEqual(len(self.window.controller.commands), original)
        self.assertIn("断开四路", self.window.settings_message.text())
        panel._apply({})

    def test_quad_receive_and_inference_rates_and_gpu_status_are_separate(self):
        panel = self.window.quad
        panel._apply(
            dict(
                lanes=[
                    dict(
                        receive_fps=49.8,
                        detection_fps=37.2,
                        inference_backend=dict(provider="DmlExecutionProvider", device="RTX 3050"),
                    )
                ]
            )
        )
        message = panel.cards[0]["message"].text()
        self.assertIn("接收 49.8 帧/秒", message)
        self.assertIn("识别 37.2 帧/秒（显卡）", message)
        self.assertIn("RTX 3050", panel.cards[0]["message"].toolTip())
        panel._apply({})

    def test_quad_confirmed_warning_is_numbered_highlighted_and_clears_on_recovery(self):
        panel = self.window.quad
        lanes = [{}, {}, dict(form_warning=dict(message="未抱头"), feedback="手部离开头侧")]
        panel._apply(dict(phase="running", lanes=lanes))
        message = panel.cards[2]["message"]
        self.assertIn("3号未抱头", message.text())
        self.assertIn("#b42318", message.styleSheet())
        self.assertTrue(message.wordWrap())
        panel._apply(dict(phase="running", lanes=[{}, {}, dict(feedback="已恢复")]))
        self.assertIn("已恢复", message.text())
        self.assertEqual(message.styleSheet(), "")
        panel._apply(dict(phase="finished", lanes=lanes))
        self.assertNotIn("3号未抱头", message.text())
        self.assertEqual(message.styleSheet(), "")

    def test_preview_bgr_conversion_keeps_colors_and_owns_its_pixels(self):
        preview = VideoPreview()
        frame = np.zeros((10, 20, 3), np.uint8)
        frame[:] = (255, 0, 0)
        preview.set_frame(frame)
        frame[:] = 0
        pixel = preview.image.pixelColor(5, 5)
        self.assertEqual((pixel.red(), pixel.green(), pixel.blue()), (0, 0, 255))
        preview.deleteLater()

    def test_quad_reset_and_manual_stop_retain_distinct_actions(self):
        panel = self.window.quad
        panel.controller = FakeController(panel._receive)
        panel.cards[0]["student_id"].setText("学生一")
        panel._apply(dict(has_group=True, phase="running"))
        self.assertEqual(panel.stop.text(), "结束本轮")
        panel.stop.click()
        self.assertEqual(panel.controller.commands[-1], ("stop", {}))
        self.assertEqual(panel.reset.text(), "复位")
        panel.reset.click()
        self.assertEqual(panel.controller.commands[-1], ("reset", {}))
        panel._event("state", dict(has_group=True, phase="saving", resetting=True))
        panel._event("reset_completed", None)
        panel._event("state", dict(has_group=False, phase="idle", remaining=60))
        self.assertEqual(panel.cards[0]["student_id"].text(), "学生一")
        self.assertEqual(panel.clock.text(), "01:00")

    def test_password_prefill_never_overwrites_new_manual_input(self):
        ready = threading.Event()
        released = threading.Event()

        def load(*_args):
            ready.set()
            released.wait(1)
            return "saved-password"

        self.window.host.setText("192.168.1.20")
        with patch("sport_vision.camera.camera_credentials.load_prefill_password", load):
            self.window._prefill_password()
            self.assertTrue(ready.wait(1))
            self.window.password.setText("new-manual-password")
            released.set()
            self.pump(lambda: not self.window.jobs.busy)
        self.assertEqual(self.window.password.text(), "new-manual-password")

    def test_invalid_generic_rtsp_port_has_chinese_feedback(self):
        self.window.source_kind.setCurrentIndex(2)
        self.window.rtsp.setText("rtsp://camera:wrong/stream")
        self.window._connect()
        self.assertIn("端口", self.window.settings_message.text())
        self.assertFalse(self.window.controller.commands)

    def test_playback_decodes_off_gui_thread_and_steps_from_displayed_pts(self):
        threads = []

        class Decoder:
            def __init__(self, _path):
                threads.append(threading.get_ident())
                self.metadata = {"duration": 0.3}
                self.index = 0

            def item(self):
                threads.append(threading.get_ident())
                return (0.0, 0.04, 0.19, 0.3)[self.index], np.zeros((60, 80, 3), dtype=np.uint8)

            def seek(self, seconds):
                self.index = max(
                    index for index, value in enumerate((0.0, 0.04, 0.19, 0.3)) if value <= seconds
                )
                return self.item()

            def next_frame(self):
                if self.index == 3:
                    return None
                self.index += 1
                return self.item()

            def previous_frame(self):
                if self.index == 0:
                    return None
                self.index -= 1
                return self.item()

            def close(self):
                threads.append(threading.get_ident())

        with patch("sport_vision.media.playback.VideoPlayback", Decoder):
            player = PlaybackWidget("fake.mp4")
            self.pump(lambda: not player.jobs.busy)
            player.step(1)
            self.pump(lambda: not player.jobs.busy)
            self.assertAlmostEqual(player.position, 0.04)
            player.step(1)
            self.pump(lambda: not player.jobs.busy)
            self.assertAlmostEqual(player.position, 0.19)
            player.step(-1)
            self.pump(lambda: not player.jobs.busy)
            self.assertAlmostEqual(player.position, 0.04)
            player.close_video()
            self.pump(lambda: not player.jobs.busy)
            self.assertTrue(all(thread != threading.main_thread().ident for thread in threads))
            player.close()
            player.deleteLater()


if __name__ == "__main__":
    unittest.main()
