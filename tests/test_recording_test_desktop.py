"""录像测试入口、设备互斥和后台关闭，不连接相机或读取真实凭据。"""

import gc
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic, sleep
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "minimal" if os.name == "nt" else "offscreen")

try:
    import numpy as np
    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtWidgets import QApplication

    from sport_vision.desktop.window import StationWindow

    QT_AVAILABLE = True
except ImportError:
    QT_AVAILABLE = False


class _Controller:
    def __init__(self, callback, **kwargs):
        self.callback = callback
        self.commands = []
        self.close_calls = 0
        self.defer_close = False

    def command(self, name, **kwargs):
        self.commands.append((name, kwargs))

    def close(self):
        self.close_calls += 1
        if not self.defer_close:
            self.callback("closed", None)


@unittest.skipUnless(QT_AVAILABLE, "未安装桌面组件")
class RecordingTestDesktopTests(unittest.TestCase):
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

    def pump(self, condition=lambda: True):
        until = monotonic() + 3
        while monotonic() < until:
            self.app.processEvents()
            if condition():
                return
            sleep(0.005)
        self.fail("界面后台任务未在预期时间完成")

    def setUp(self):
        self.temp = self.enterContext(TemporaryDirectory())
        self.enterContext(
            patch("sport_vision.camera.camera_credentials.load_prefill_password", return_value="")
        )
        self.window = StationWindow(
            Path(self.temp), controller_factory=_Controller, recording_test_factory=_Controller
        )
        self.window.show()
        self.pump(lambda: not self.window.jobs.busy)
        self.window._apply_state({"initialized": True, "phase": "idle", "connected": False})
        self.window.source_kind.setCurrentIndex(self.window.source_kind.findData("usb"))
        self.window.usb_index.setValue(2)
        self.panel = self.window.recording_test

    def tearDown(self):
        if self.panel.controller:
            self.panel.controller.defer_close = False
            if self.window._closing and not self.panel._controller_closed:
                self.panel.controller.callback("closed", None)
        self.window.close()
        self.pump(lambda: not self.window.isVisible())
        self.window.deleteLater()
        self.app.processEvents()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        del self.window
        gc.collect()

    def test_entry_starts_replay_without_camera_or_athlete(self):
        self.assertEqual(self.window.navigation.item(5).text(), "录像测试")
        self.assertEqual(self.window.pages.widget(5), self.panel)
        self.assertIsNone(self.panel.controller)
        self.panel._start()
        name, values = self.panel.controller.commands[-1]
        self.assertEqual(name, "start")
        self.assertIsNone(values["source"])
        self.assertTrue(values["replay_only"])
        self.assertFalse(values["formal_flow"])
        self.assertEqual(self.panel.mode.currentText(), "录屏模型推理")
        self.assertEqual(values["segment_seconds"], 600)
        self.assertTrue(values["inference_enabled"])
        self.assertIsNone(values["inference_video"])
        self.assertEqual(values["directory"], str(Path(self.temp) / "recording-tests"))
        self.assertFalse(
            any(name in {"connect", "prepare"} for name, _ in self.window.controller.commands)
        )
        self.assertTrue(self.panel.busy)
        self.assertFalse(self.window.device_form.isEnabled())

    def test_existing_single_and_sync_connections_block_start(self):
        self.window._apply_state({"connected": True})
        self.panel._start()
        self.assertIsNone(self.panel.controller)
        self.assertIn("断开摄像头", self.panel.feedback.text())
        self.window._apply_state({"connected": False})
        self.window.quad._apply({"lanes": [{"connected": True}]})
        self.panel._start()
        self.assertIsNone(self.panel.controller)
        self.assertIn("同步测试", self.panel.feedback.text())

    def test_running_recording_blocks_single_dual_and_quad_connect(self):
        self.panel._start()
        primary_commands = list(self.window.controller.commands)
        self.window._connect()
        self.window._prepare()
        self.assertEqual(self.window.controller.commands, primary_commands)
        self.assertIn("停止录像测试", self.window.feedback.text())
        for panel in self.window.sync_panels:
            panel._connect()
            self.assertIn("停止录像测试", panel.feedback.text())
            self.assertIsNone(panel.controller)

    def test_stats_frame_mailbox_and_inference_summary(self):
        self.panel._start()
        self.panel._event(
            "state",
            {
                "phase": "recording",
                "running": True,
                "elapsed": 3661,
                "disconnects": 3,
                "reconnects": 2,
                "saved_segments": 6,
                "failed_segments": 1,
                "inference": {"device": "CPU", "frames": 1234, "fps": 19.5},
            },
        )
        self.assertIn("01:01:01", self.panel.metrics.text())
        self.assertNotIn("断流", self.panel.metrics.text())
        self.assertNotIn("重连", self.panel.metrics.text())
        self.assertNotIn("已保存", self.panel.metrics.text())
        self.assertIn("1234", self.panel.inference_status.text())
        self.assertIn("19.5", self.panel.inference_status.text())
        last = np.full((80, 120, 3), 123, np.uint8)

        def send():
            for _ in range(20):
                self.panel._receive("frame", np.zeros((80, 120, 3), np.uint8))
            self.panel._receive("frame", last)

        thread = Thread(target=send)
        thread.start()
        thread.join()
        self.assertIs(self.panel._frame, last)
        self.panel._show_frame()
        self.assertIsNone(self.panel._frame)
        self.assertEqual(self.panel.preview.image.width(), 120)

    def test_stop_keeps_camera_locked_until_background_finishes(self):
        self.panel._start()
        self.panel._event("state", {"phase": "recording", "running": True})
        self.panel._stop()
        self.assertEqual(self.panel.controller.commands[-1][0], "stop")
        self.assertTrue(self.panel.busy)
        self.assertFalse(self.panel.start_button.isEnabled())
        self.panel._event("state", {"phase": "finished", "running": False})
        self.assertFalse(self.panel.busy)
        self.assertTrue(self.panel.start_button.isEnabled())
        self.assertTrue(self.window.device_form.isEnabled())

    def test_close_waits_for_recording_before_closing_log_controller(self):
        self.panel._start()
        self.panel.controller.defer_close = True
        self.window.close()
        self.pump()
        self.assertEqual(self.panel.controller.close_calls, 1)
        self.assertEqual(self.window.controller.close_calls, 0)
        self.assertTrue(self.window.isVisible())
        self.panel.controller.callback("closed", None)
        self.pump(lambda: not self.window.isVisible())
        self.assertEqual(self.window.controller.close_calls, 1)

    def test_stopped_session_stays_locked_until_background_cleanup_releases_camera(self):
        self.panel._start()
        self.panel._event("state", {"phase": "finished", "running": False, "cleanup_pending": True})
        self.assertTrue(self.panel.busy)
        self.assertFalse(self.panel.start_button.isEnabled())
        self.assertFalse(self.panel.stop_button.isEnabled())
        self.assertFalse(self.window.device_form.isEnabled())
        original_commands = list(self.window.controller.commands)
        self.window._connect()
        self.window.quad._connect()
        self.panel._start()
        self.assertEqual(self.window.controller.commands, original_commands)
        self.assertEqual(len(self.panel.controller.commands), 1)
        self.assertIn("停止录像测试", self.window.quad.feedback.text())
        self.panel._event(
            "state", {"phase": "finished", "running": False, "cleanup_pending": False}
        )
        self.assertFalse(self.panel.busy)
        self.assertTrue(self.panel.start_button.isEnabled())
        self.assertTrue(self.window.device_form.isEnabled())

    def test_record_only_mode_disables_inference_source_and_passes_mode(self):
        self.panel.mode.setCurrentIndex(0)
        self.assertFalse(self.panel.inference_video.isEnabled())
        self.assertFalse(self.panel.choose_inference_video.isEnabled())
        self.panel._start()
        self.assertFalse(self.panel.controller.commands[-1][1]["inference_enabled"])
        self.panel._event(
            "state", {"phase": "recording", "running": True, "inference": {"enabled": False}}
        )
        self.assertEqual(self.panel.inference_status.text(), "")

    def test_unavailable_backend_does_not_leave_controls_or_close_locked(self):
        def unavailable(*args, **kwargs):
            raise OSError("录像后台暂不可用")

        self.panel._factory = unavailable
        self.panel._start()
        self.assertFalse(self.panel.busy)
        self.assertTrue(self.panel.start_button.isEnabled())
        self.assertTrue(self.window._recording_test_closed)
        self.assertIn("录像后台暂不可用", self.panel.feedback.text())

    def test_saved_playlist_is_prefilled_when_settings_finish_loading(self):
        playlist = str(Path(self.temp) / "recording-test-playlist.json")
        self.window._settings_loaded(
            {
                "recording_test_inference_video": playlist,
                "recording_test_inference_label": "三百人测试班 · 下午录像",
            },
            None,
        )
        self.pump(lambda: not self.window.jobs.busy)
        self.assertEqual(self.panel.inference_video.text(), playlist)
        self.assertIn("三百人测试班", self.panel.inference_video.toolTip())
        self.assertIn("直到停止", self.panel.inference_video.toolTip())
        self.panel._start()
        self.assertEqual(self.panel.controller.commands[-1][1]["inference_video"], playlist)

    def test_late_defaults_do_not_replace_manual_material_or_running_playlist(self):
        self.panel.inference_video.setText("老师选择的录像.mp4")
        self.panel.inference_video.setModified(True)
        self.window.settings["recording_test_inference_video"] = "默认素材.json"
        self.panel.load_settings()
        self.assertEqual(self.panel.inference_video.text(), "老师选择的录像.mp4")
        self.panel.inference_video.setModified(False)
        self.panel.load_settings()
        self.panel._start()
        self.window.settings["recording_test_inference_video"] = "后来更新的素材.json"
        self.panel.load_settings()
        self.assertEqual(self.panel.inference_video.text(), "默认素材.json")

    def test_playlist_progress_shows_item_order_and_completed_loops(self):
        self.panel._apply(
            {
                "phase": "recording",
                "running": True,
                "inference": {
                    "device": "CPU",
                    "frames": 123,
                    "fps": 20,
                    "playlist_label": "下午三百人班",
                    "video": "第三段.mp4",
                    "video_count": 31,
                    "video_index": 3,
                    "loops": 2,
                },
            }
        )
        self.assertIn("素材 3/31", self.panel.inference_status.text())
        self.assertIn("已循环 2 轮", self.panel.inference_status.text())
        self.assertIn("下午三百人班", self.panel.inference_status.toolTip())
        self.assertIn("第三段.mp4", self.panel.inference_status.toolTip())
        self.panel._apply({"phase": "finished", "running": False})

    def test_material_picker_accepts_json_and_marks_user_choice(self):
        with patch(
            "sport_vision.desktop.recording_test.QFileDialog.getOpenFileName",
            return_value=("老师选择的清单.json", ""),
        ) as picker:
            self.panel._choose_inference_video()
        self.assertIn("*.json", picker.call_args.args[3])
        self.assertEqual(self.panel.inference_video.text(), "老师选择的清单.json")
        self.assertTrue(self.panel.inference_video.isModified())

    def test_running_real_inference_can_be_stopped_and_waits_for_save(self):
        self.panel._start()
        self.panel._event(
            "state",
            {
                "phase": "recording",
                "running": True,
                "cleanup_pending": False,
                "inference": {"enabled": True, "device": "CPU", "frames": 20, "fps": 19.5},
            },
        )
        self.assertTrue(self.panel.stop_button.isEnabled())
        self.panel.stop_button.click()
        self.assertEqual(self.panel.controller.commands[-1][0], "stop")
        self.assertEqual(self.panel.state["phase"], "saving")
        self.assertTrue(self.panel.busy)
        self.assertFalse(self.panel.stop_button.isEnabled())

    def test_combined_mode_uses_camera_and_replay_and_shows_two_previews(self):
        self.window.navigation.setCurrentRow(5)
        self.panel.mode.setCurrentIndex(2)
        self.app.processEvents()
        self.assertEqual(self.panel.mode.currentText(), "摄像头录像＋录屏推理")
        self.assertTrue(self.panel.inference_view.isVisible())
        self.assertTrue(self.panel.camera_title.isVisible())
        self.assertTrue(self.panel.settings_button.isEnabled())
        self.assertTrue(self.panel.segment_minutes.isVisible())
        self.assertEqual(self.panel.start_button.text(), "开始组合测试")
        self.assertEqual(self.panel.preview.minimumWidth(), 280)
        self.assertEqual(self.panel.inference_preview.minimumWidth(), 280)
        self.panel._start()
        name, values = self.panel.controller.commands[-1]
        self.assertEqual(name, "start")
        self.assertEqual(values["source"], 2)
        self.assertTrue(values["inference_enabled"])
        self.assertFalse(values["replay_only"])

    def test_combined_frame_mailboxes_keep_each_latest_image_without_crossing(self):
        self.panel.mode.setCurrentIndex(2)
        self.panel._apply({"phase": "recording", "running": True, "camera_connected": True})
        camera = np.zeros((80, 120, 3), np.uint8)
        camera[:, :, 2] = 211
        inference = np.zeros((70, 110, 3), np.uint8)
        inference[:, :, 0] = 233

        def send():
            for _ in range(50):
                self.panel._receive("frame", np.zeros_like(camera))
                self.panel._receive("inference_frame", np.zeros_like(inference))
            self.panel._receive("frame", camera)
            self.panel._receive("inference_frame", inference)

        thread = Thread(target=send)
        thread.start()
        thread.join()
        self.assertIs(self.panel._frame, camera)
        self.assertIs(self.panel._inference_frame, inference)
        self.panel._show_frame()
        self.assertIsNone(self.panel._frame)
        self.assertIsNone(self.panel._inference_frame)
        self.assertEqual(self.panel.preview.image.width(), 120)
        self.assertEqual(self.panel.inference_preview.image.width(), 110)
        self.assertEqual(self.panel.preview.image.pixelColor(0, 0).red(), 211)
        self.assertEqual(self.panel.inference_preview.image.pixelColor(0, 0).blue(), 233)
        self.panel._apply({"phase": "finished", "running": False})

    def test_camera_outage_clears_left_and_pending_frame_while_inference_keeps_updating(self):
        self.panel.mode.setCurrentIndex(2)
        self.panel._apply({"phase": "recording", "running": True, "camera_connected": True})
        camera = np.full((80, 120, 3), 90, np.uint8)
        inference = np.full((70, 110, 3), 170, np.uint8)
        self.panel._receive("frame", camera)
        self.panel._receive("inference_frame", inference)
        self.panel._show_frame()
        self.panel._receive("frame", camera)
        self.panel._apply(
            {"phase": "connecting", "running": True, "camera_connected": False, "disconnects": 1}
        )
        self.assertTrue(self.panel.preview.image.isNull())
        self.assertIsNone(self.panel._frame)
        self.assertFalse(self.panel.inference_preview.image.isNull())
        self.assertIn("摄像头已中断", self.panel.preview.empty_text)
        updated = np.full((75, 115, 3), 200, np.uint8)
        self.panel._receive("frame", camera)
        self.panel._receive("inference_frame", updated)
        self.panel._show_frame()
        self.assertTrue(self.panel.preview.image.isNull())
        self.assertEqual(self.panel.inference_preview.image.width(), 115)
        self.panel._apply({"camera_connected": False})
        self.assertEqual(self.panel.inference_preview.image.width(), 115)
        self.panel._apply({"camera_connected": True})
        self.panel._receive("frame", camera)
        self.panel._show_frame()
        self.assertFalse(self.panel.preview.image.isNull())
        self.panel._apply({"phase": "finished", "running": False})

    def test_switching_modes_clears_both_previews_and_restores_single_view(self):
        self.window.navigation.setCurrentRow(5)
        self.panel.mode.setCurrentIndex(2)
        self.panel._receive("frame", np.ones((40, 50, 3), np.uint8))
        self.panel._receive("inference_frame", np.ones((40, 50, 3), np.uint8))
        self.panel._show_frame()
        self.assertFalse(self.panel.preview.image.isNull())
        self.assertFalse(self.panel.inference_preview.image.isNull())
        self.panel._receive("frame", np.ones((40, 50, 3), np.uint8))
        self.panel._receive("inference_frame", np.ones((40, 50, 3), np.uint8))
        self.panel.mode.setCurrentIndex(1)
        self.assertTrue(self.panel.preview.image.isNull())
        self.assertTrue(self.panel.inference_preview.image.isNull())
        self.assertIsNone(self.panel._frame)
        self.assertIsNone(self.panel._inference_frame)
        self.assertTrue(self.panel.inference_view.isHidden())
        self.assertTrue(self.panel.camera_title.isHidden())
        self.assertEqual(self.panel.preview.minimumWidth(), 420)
        self.assertEqual(self.panel.start_button.text(), "开始回放推理")

    def test_formal_mode_uses_realtime_camera_and_full_round_flow_with_two_previews(self):
        self.window.navigation.setCurrentRow(5)
        self.assertEqual(self.panel.mode.currentIndex(), 1)
        self.assertEqual(self.panel.timer.interval(), 200)
        self.assertEqual(self.panel.inference_preview.empty_text, "等待录屏推理画面")
        self.assertEqual(self.panel.mode.count(), 4)
        self.panel.mode.setCurrentIndex(3)
        self.app.processEvents()
        self.assertEqual(self.panel.mode.currentText(), "现场流程压力测试")
        self.assertTrue(self.panel.camera_title.isVisible())
        self.assertTrue(self.panel.inference_view.isVisible())
        self.assertEqual(self.panel.inference_title.text(), "现场流程画面")
        self.assertEqual(self.panel.inference_preview.empty_text, "等待现场流程画面")
        self.assertTrue(self.panel.settings_button.isEnabled())
        self.assertTrue(self.panel.segment_minutes.isVisible())
        self.assertEqual(self.panel.start_button.text(), "开始压力测试")
        self.assertEqual(self.panel.timer.interval(), 33)
        self.assertIn("原帧率", self.panel.mode.toolTip())
        self.assertIn("不写入学生成绩", self.panel.mode.toolTip())
        self.panel.inference_video.setText("31段素材.json")
        self.panel._start()
        name, values = self.panel.controller.commands[-1]
        self.assertEqual(name, "start")
        self.assertEqual(values["source"], 2)
        self.assertEqual(values["inference_video"], "31段素材.json")
        self.assertTrue(values["formal_flow"])
        self.assertTrue(values["inference_enabled"])
        self.assertFalse(values["replay_only"])
        self.assertFalse(self.panel.mode.isEnabled())

    def test_formal_stats_distinguish_input_inference_replacements_and_camera_outages(self):
        self.panel.mode.setCurrentIndex(3)
        self.panel._apply(
            {
                "phase": "recording",
                "running": True,
                "camera_connected": True,
                "disconnects": 2,
                "inference": {
                    "device": "CPU",
                    "frames": 480,
                    "fps": 20.8,
                    "input_fps": 49.9,
                    "input_frames": 1200,
                    "submitted": 1190,
                    "skipped": 39,
                    "rounds_started": 2,
                    "rounds_completed": 1,
                    "round_phase": "running",
                    "count": 5,
                    "video_count": 31,
                    "video_index": 3,
                    "loops": 0,
                    "records_path": "独立压力记录/records.sqlite3",
                },
            }
        )
        text = self.panel.inference_status.text()
        for expected in (
            "输入 49.9 帧/秒",
            "完成推理 20.8 帧/秒",
            "替换 39 帧",
            "第 2 轮",
            "测试中",
            "次数 5",
            "已完成 1 轮",
            "素材 3/31",
        ):
            self.assertIn(expected, text)
        self.assertNotIn("running", text)
        self.assertIn("断流 2 次", self.panel.metrics.text())
        self.assertNotIn("断流 39", self.panel.metrics.text())
        self.assertIn("独立压力记录/records.sqlite3", self.panel.inference_status.toolTip())
        self.panel._apply({"inference": {"round_phase": "prep", "count": None}})
        self.assertIn("准备中", self.panel.inference_status.text())
        self.assertIn("次数 —", self.panel.inference_status.text())
        self.panel._apply({"phase": "finished", "running": False})

    def test_formal_round_video_failure_stays_visible_beside_successful_continuous_recording(self):
        self.panel.mode.setCurrentIndex(3)
        self.panel._apply(
            {
                "phase": "recording",
                "running": True,
                "saved_segments": 12,
                "failed_segments": 0,
                "inference": {
                    "round_recording_status": "failed",
                    "round_record_status": "saved",
                    "last_round_recording_status": "failed",
                    "round_video_errors": 2,
                    "last_round_video_error": (
                        "摄像头连接失败：rtsp://admin:testing-secret@camera.local/stream"
                    ),
                },
            }
        )
        text = self.panel.inference_status.text()
        self.assertIn("本轮录像：保存失败", text)
        self.assertIn("本轮记录：已保存", text)
        self.assertIn("上轮录像：保存失败", text)
        self.assertIn("累计录像失败 2 轮", text)
        self.assertNotIn("failed", text)
        self.assertNotIn("saved", text)
        self.assertIn("已保存 12 段", self.panel.metrics.text())
        self.assertIn("失败 0 段", self.panel.metrics.text())
        self.assertIn("最近单轮录像错误：摄像头连接失败", self.panel.inference_status.toolTip())
        self.assertNotIn("testing-secret", self.panel.inference_status.toolTip())
        self.panel._apply(
            {
                "inference": {
                    "round_recording_status": "recording",
                    "round_record_status": "not_started",
                    "last_round_recording_status": "failed",
                    "round_video_errors": 2,
                }
            }
        )
        text = self.panel.inference_status.text()
        self.assertIn("本轮录像：录像中", text)
        self.assertIn("上轮录像：保存失败", text)
        self.assertIn("累计录像失败 2 轮", text)
        self.panel._apply({"phase": "finished", "running": False})

    def test_formal_final_record_failure_keeps_round_status_and_error_visible(self):
        self.panel.mode.setCurrentIndex(3)
        self.panel._apply(
            {
                "phase": "finished",
                "running": False,
                "saved_segments": 3,
                "failed_segments": 0,
                "inference": {
                    "rounds_started": 1,
                    "round_phase": "finished",
                    "round_recording_status": "saved",
                    "round_record_status": "failed",
                    "round_video_errors": 0,
                    "error": "压力记录保存失败：测试磁盘已满",
                },
            }
        )
        text = self.panel.inference_status.text()
        self.assertIn("第 1 轮", text)
        self.assertIn("本轮录像：已保存", text)
        self.assertIn("本轮记录：保存失败", text)
        self.assertIn("累计录像失败 0 轮", text)
        self.assertIn("压力记录保存失败：测试磁盘已满", text)
        self.assertNotIn("上轮录像", text)
        self.assertIn("已保存 3 段", self.panel.metrics.text())

    def test_formal_camera_outage_keeps_formal_flow_image_updating(self):
        self.panel.mode.setCurrentIndex(3)
        self.panel._apply({"phase": "recording", "running": True, "camera_connected": True})
        camera = np.full((80, 120, 3), 90, np.uint8)
        formal = np.full((70, 110, 3), 170, np.uint8)
        self.panel._receive("frame", camera)
        self.panel._receive("inference_frame", formal)
        self.panel._show_frame()
        self.assertEqual(self.panel.preview.image.width(), 120)
        self.assertEqual(self.panel.inference_preview.image.width(), 110)
        self.panel._apply(
            {"phase": "connecting", "running": True, "camera_connected": False, "disconnects": 1}
        )
        self.assertTrue(self.panel.preview.image.isNull())
        self.assertIsNone(self.panel._frame)
        self.assertFalse(self.panel.inference_preview.image.isNull())
        self.panel._receive("frame", camera)
        self.panel._receive("inference_frame", np.full((75, 115, 3), 200, np.uint8))
        self.panel._show_frame()
        self.assertTrue(self.panel.preview.image.isNull())
        self.assertEqual(self.panel.inference_preview.image.width(), 115)
        self.panel._apply({"phase": "finished", "running": False})
        self.panel.mode.setCurrentIndex(1)
        self.assertTrue(self.panel.preview.image.isNull())
        self.assertTrue(self.panel.inference_preview.image.isNull())
        self.assertTrue(self.panel.inference_view.isHidden())
        self.assertEqual(self.panel.timer.interval(), 200)
        self.assertEqual(self.panel.inference_preview.empty_text, "等待录屏推理画面")

    def test_formal_mode_validates_camera_source_before_starting_backend(self):
        self.panel.mode.setCurrentIndex(3)
        with patch.object(self.window, "_source", side_effect=ValueError("摄像头地址不可用")):
            self.panel._start()
        self.assertIsNone(self.panel.controller)
        self.assertIn("摄像头地址不可用", self.panel.feedback.text())


if __name__ == "__main__":
    unittest.main()
