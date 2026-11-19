"""用本地合成码流验证长时间录像入口，不访问现场摄像头。"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
import unittest

import numpy as np

from sport_vision.application.recording_test import RecordingTestController, RecordingTestServices
from sport_vision.camera.camera_feed import CameraFeed
from sport_vision.camera.network_feed import read_network
from tests.helpers.videos import decoded, make_video
from tests.helpers.poses import core


class RecordingTestIntegrationTests(unittest.TestCase):
    def test_combined_previews_survive_camera_outage_and_keep_original_recordings(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        source = folder / "source.mp4"
        make_video(source)

        class ReplayFeed(CameraFeed):
            def __enter__(self):
                self._thread.start()
                return self

            def _read(self):
                while not self._stop.is_set():
                    self.error = ""
                    read_network(self, source, realtime=True)
                    if self._stop.is_set():
                        return
                    self.error = "组合测试模拟断流"
                    self.latest = None
                    self._stream_failed(self.error)
                    if self._stop.wait(0.3):
                        return

        class ReplayLoad:
            is_alive = False

            def start(self):
                self.is_alive = True

            def poll(self):
                return {
                    "ready": True,
                    "frames": 10,
                    "error": "",
                    "video_count": 31,
                    "video_index": 2,
                }

            def take_preview(self):
                frame = np.zeros((200, 300, 3), dtype=np.uint8)
                frame[:, :, 0] = 180
                return frame, [core()]

            def close(self):
                self.is_alive = False

        events = []
        controller = RecordingTestController(
            lambda kind, value: events.append((kind, value)),
            folder / "client",
            services=RecordingTestServices(
                feed=ReplayFeed, load_factory=lambda *a, **k: ReplayLoad()
            ),
            start_thread=False,
        )
        inferred_while_disconnected = False
        with self.assertLogs("sport_vision.client", level="INFO"):
            try:
                controller._dispatch(
                    "start",
                    {
                        "source": "rtsp://192.0.2.1/video",
                        "directory": folder / "recording-tests",
                        "segment_seconds": 0.25,
                        "inference_enabled": True,
                        "replay_only": False,
                    },
                )
                deadline = monotonic() + 8
                while monotonic() < deadline:
                    before = len(events)
                    controller._tick()
                    state = controller._state()
                    if (
                        not state["camera_connected"]
                        and any(kind == "inference_frame" for kind, _ in events[before:])
                        and state["disconnects"]
                    ):
                        inferred_while_disconnected = True
                    if (
                        state["saved_segments"]
                        and state["reconnects"]
                        and inferred_while_disconnected
                    ):
                        break
                    if not state["running"]:
                        self.fail(state["feedback"])
                    sleep(0.005)
                else:
                    self.fail("组合模式未同时完成双画面更新、录像与断流恢复")
            finally:
                controller._dispatch("shutdown", {})
        camera_frames = [value for kind, value in events if kind == "frame"]
        inference_frames = [value for kind, value in events if kind == "inference_frame"]
        self.assertTrue(camera_frames)
        self.assertTrue(inference_frames)
        self.assertTrue(all(frame.shape == (96, 160, 3) for frame in camera_frames))
        self.assertTrue(all(frame.shape == (200, 300, 3) for frame in inference_frames))
        summary = json.loads((controller._output_dir / "summary.json").read_text(encoding="utf-8"))
        self.assertFalse(summary["running"])
        self.assertFalse(summary["replay_only"])
        for segment in summary["segments"]:
            if segment["saved"]:
                self.assertTrue(decoded(Path(segment["video_path"])))
        self.assertFalse((folder / "client" / "records.sqlite3").exists())

    def test_real_packet_recording_rotates_recovers_and_preserves_summary(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        source = folder / "source.mp4"
        make_video(source)

        class ReplayFeed(CameraFeed):
            def __enter__(self):
                # 使用真实解码/录像线程，跳过只用于物理设备的占用锁。
                self._thread.start()
                return self

            def _read(self):
                while not self._stop.is_set():
                    self.error = ""
                    read_network(self, source, realtime=True)
                    if self._stop.is_set():
                        return
                    self.error = "模拟摄像头断流"
                    self.latest = None
                    self._stream_failed(self.error)
                    if self._stop.wait(0.1):
                        return

        controller = RecordingTestController(
            lambda *_: None,
            folder / "client",
            services=RecordingTestServices(feed=ReplayFeed),
            start_thread=False,
        )
        with self.assertLogs("sport_vision.client", level="INFO"):
            try:
                controller._dispatch(
                    "start",
                    {
                        "source": "rtsp://test-user:private-pass@192.0.2.1/video",
                        "directory": folder / "recording-tests",
                        "segment_seconds": 0.25,
                    },
                )
                deadline = monotonic() + 10
                while monotonic() < deadline:
                    controller._tick()
                    state = controller._state()
                    if state["saved_segments"] >= 2 and state["reconnects"] >= 1:
                        break
                    if not state["running"]:
                        self.fail(state["feedback"])
                    sleep(0.005)
                else:
                    self.fail("本地录像未完成分段和断流恢复")
            finally:
                controller._dispatch("shutdown", {})
        summary_path = next((folder / "recording-tests").glob("*/summary.json"))
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        self.assertFalse(summary["running"])
        self.assertGreaterEqual(summary["saved_segments"], 2)
        self.assertGreaterEqual(summary["disconnects"], 1)
        self.assertGreaterEqual(summary["reconnects"], 1)
        events_text = (summary_path.parent / "events.jsonl").read_text(encoding="utf-8")
        events = [json.loads(line) for line in events_text.splitlines()]
        self.assertTrue(any(event["type"] == "disconnected" for event in events))
        self.assertTrue(any(event["type"] == "reconnected" for event in events))
        self.assertEqual(events[-1]["type"], "stopped")
        self.assertNotIn("private-pass", events_text)
        self.assertNotIn("test-user", events_text)
        for segment in summary["segments"]:
            if segment["saved"]:
                self.assertTrue(decoded(Path(segment["video_path"])))
        self.assertFalse((folder / "client" / "records.sqlite3").exists())
