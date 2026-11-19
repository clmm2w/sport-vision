"""可控时钟与假摄像头验证整夜录像的分段、断流恢复和保存。"""

import json
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest

import numpy as np

from sport_vision.application.recording_test import RecordingTestController, RecordingTestServices
from sport_vision.camera.camera_frames import CameraFrame


class _Clock:
    now = 100.0

    def __call__(self):
        return self.now


class _Feed:
    def __init__(self, source, clock, **kwargs):
        self.source, self.clock = source, clock
        self.error = ""
        self.receive_fps = 0
        self.closed = False
        self.set_frame()

    def set_frame(self, token="stream-1"):
        self.latest = CameraFrame(
            self.clock(),
            np.zeros((20, 30, 3), np.uint8),
            received_at=self.clock(),
            stream_id=token,
            sequence=1,
            source_pts=0,
            time_base="1/50",
        )

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.closed = True

    def diagnostic_snapshot(self):
        return {"stream_id": getattr(self.latest, "stream_id", None)}


class _Recorder:
    raw_stream = True

    def __init__(self, directory, order, **kwargs):
        self.directory, self.order = directory, order
        self.last_path = self.last_saved_path = None
        self.error = ""
        self.finished = False
        self.block = None

    def start(self, now, label):
        self.directory.mkdir(parents=True)
        self.last_path = self.directory / "original.mp4"
        self.last_path.write_bytes("保留的测试视频".encode("utf-8"))
        self.order.append(("start", self.directory.name))

    def finish(self):
        if self.block is not None:
            self.block.wait(2)
        self.finished = True
        self.order.append(("finish", self.directory.name))
        if not self.error:
            self.last_saved_path = self.last_path


class RecordingTestTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.clock = _Clock()
        self.events, self.feeds, self.recorders, self.order = [], [], [], []
        self.free = 10 * 1024**3

        def feed(source, **kwargs):
            value = _Feed(source, self.clock, **kwargs)
            self.feeds.append(value)
            return value

        def recorder(directory, **kwargs):
            value = _Recorder(directory, self.order, **kwargs)
            self.recorders.append(value)
            return value

        self.controller = RecordingTestController(
            lambda kind, value: self.events.append((kind, value)),
            self.folder,
            services=RecordingTestServices(
                clock=self.clock,
                feed=feed,
                recorder=recorder,
                disk_usage=lambda path: SimpleNamespace(free=self.free),
                awake_factory=lambda: nullcontext(True),
            ),
            start_thread=False,
        )
        self.addCleanup(self.controller._stop)

    def start(self, **kwargs):
        self.controller._dispatch(
            "start", {"source": 0, "directory": self.folder / "videos", **kwargs}
        )
        self.controller._tick()

    def tick(self, seconds=0.1, token="stream-1"):
        self.clock.now += seconds
        self.feeds[-1].set_frame(token)
        self.controller._tick()

    def summary(self):
        return json.loads(
            (self.controller._output_dir / "summary.json").read_text(encoding="utf-8")
        )

    def journal(self):
        return [
            json.loads(line)
            for line in (self.controller._output_dir / "events.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]

    def test_stop_saves_video_and_journals_without_creating_student_records(self):
        self.start()
        self.tick()
        self.controller._dispatch("stop", {})
        summary = self.summary()
        self.assertEqual(summary["phase"], "finished")
        self.assertFalse(summary["running"])
        self.assertEqual(summary["saved_segments"], 1)
        self.assertEqual(summary["disconnects"], 0)
        self.assertTrue(self.feeds[0].closed)
        self.assertTrue(Path(summary["segments"][0]["video_path"]).is_file())
        self.assertEqual(self.journal()[-1]["type"], "stopped")
        self.assertEqual(list(self.folder.rglob("*.sqlite3")), [])
        previous = self.controller._output_dir
        self.start()
        self.assertNotEqual(self.controller._output_dir, previous)

    def test_normal_segment_subscribes_next_before_finalizing_old_and_is_not_outage(self):
        self.start(segment_seconds=1)
        self.tick(1.1)
        self.assertEqual(
            self.order[:3],
            [
                ("start", "segment-000001"),
                ("start", "segment-000002"),
                ("finish", "segment-000001"),
            ],
        )
        self.assertEqual(self.controller._disconnects, 0)
        self.assertEqual(self.controller._saved_segments, 1)
        self.controller._stop()
        self.assertEqual(self.summary()["saved_segments"], 2)

    def test_one_outage_is_counted_once_and_recovery_records_a_new_segment(self):
        self.start()
        self.feeds[0].error = "网络摄像头连接或解码失败，请检查设备和网络。"
        self.recorders[0].error = "摄像头视频流已中断，本轮原始录像未完整保存，请重新测试。"
        for _ in range(3):
            self.controller._tick()
        self.assertEqual(self.controller._disconnects, 1)
        self.assertEqual(self.controller._failed_segments, 1)
        self.feeds[0].error = ""
        self.tick(token="stream-2")
        self.assertEqual(self.controller._reconnects, 1)
        self.assertEqual(len(self.recorders), 2)
        self.controller._stop()
        self.assertEqual(self.summary()["saved_segments"], 1)
        self.assertEqual(sum(item["type"] == "disconnected" for item in self.journal()), 1)
        self.assertEqual(sum(item["type"] == "reconnected" for item in self.journal()), 1)

    def test_new_stream_is_detected_even_if_transient_error_was_missed(self):
        self.start()
        self.tick(token="stream-2")
        self.assertEqual(self.controller._disconnects, 1)
        self.assertEqual(self.controller._reconnects, 1)
        self.assertEqual(self.controller._failed_segments, 1)
        self.assertTrue(self.controller._state()["camera_connected"])

    def test_no_frames_timeout_closes_old_connection_before_opening_another(self):
        self.start()
        self.clock.now += 3.1
        self.controller._tick()
        self.assertEqual(self.controller._disconnects, 1)
        self.assertTrue(self.feeds[0].closed)
        self.assertEqual(len(self.feeds), 1)
        self.controller._tick()
        self.assertEqual(len(self.feeds), 2)
        self.controller._tick()
        self.assertEqual(self.controller._reconnects, 1)

    def test_static_camera_with_live_receive_rate_does_not_count_as_disconnect(self):
        self.start()
        self.feeds[0].receive_fps = 50
        self.clock.now += 30
        self.controller._tick()
        self.assertTrue(self.controller._running)
        self.assertEqual(self.controller._disconnects, 0)

    def test_low_disk_stops_and_keeps_current_file(self):
        self.start()
        self.free = 500 * 1024**2
        self.tick(5.1)
        self.assertFalse(self.controller._running)
        self.assertEqual(self.controller._phase, "error")
        self.assertIn("空间不足", self.summary()["feedback"])
        self.assertTrue(self.recorders[0].last_path.is_file())

    def test_blocked_writer_stops_with_bounded_wait_and_rejects_reuse(self):
        self.start()
        blocker = Event()
        self.recorders[0].block = blocker
        self.addCleanup(blocker.set)
        self.controller.FINISH_TIMEOUT = 0.01
        self.controller._stop()
        self.assertEqual(self.controller._phase, "error")
        self.assertEqual(self.summary()["failed_segments"], 1)
        with self.assertRaisesRegex(ValueError, "仍在收尾"):
            self.start()

    def test_persisted_diagnostics_hide_connection_credentials(self):
        self.start(source="rtsp://camera-user:private-password@192.0.2.1/live?token=private-token")
        self.feeds[
            0
        ].error = "读取失败 rtsp://camera-user:private-password@192.0.2.1/live?token=private-token"
        self.controller._tick()
        self.controller._stop()
        output = "\n".join(
            path.read_text(encoding="utf-8") for path in self.controller._output_dir.glob("*.json*")
        )
        self.assertIn("192.0.2.1", output)
        for secret in ("camera-user", "private-password", "private-token"):
            self.assertNotIn(secret, output)

    def test_inference_failure_stops_video_and_closes_load_without_claiming_pure_recording(self):
        class Load:
            is_alive = True
            error = ""

            def start(self):
                self.started = True

            def poll(self):
                return {"backend": "CPUExecutionProvider", "frames": 25, "error": self.error}

            def close(self):
                self.is_alive = False

        load = Load()
        self.controller._services.load_factory = lambda video, **kwargs: load
        self.start(inference_enabled=True, inference_video="历史实拍.mp4")
        self.assertTrue(load.started)
        self.assertTrue(self.controller._state()["inference"]["enabled"])
        self.assertFalse(self.controller._state()["cleanup_pending"])
        load.error = "模型进程异常退出"
        self.tick()
        summary = self.summary()
        self.assertFalse(summary["running"])
        self.assertEqual(summary["phase"], "error")
        self.assertIn("模型压力测试已中断", summary["feedback"])
        self.assertEqual(summary["inference"]["frames"], 25)
        self.assertFalse(load.is_alive)

    def test_shutdown_waits_for_camera_lock_and_pending_cleanup(self):
        self.start()
        thread = SimpleNamespace(alive=True)
        thread.is_alive = lambda: thread.alive
        self.feeds[0]._thread = thread
        self.controller._dispatch("shutdown", {})
        self.assertFalse(self.controller._closed)
        self.assertTrue(self.controller._state()["cleanup_pending"])
        with self.assertRaisesRegex(ValueError, "仍在关闭"):
            self.start()
        thread.alive = False
        self.controller._tick()
        self.assertTrue(self.controller._closed)
        self.assertFalse(self.controller._state()["cleanup_pending"])

    def test_system_awake_request_is_restored_on_stop(self):
        from contextlib import contextmanager

        calls = []

        @contextmanager
        def awake():
            calls.append("申请")
            try:
                yield True
            finally:
                calls.append("恢复")

        self.controller._services.awake_factory = awake
        self.start()
        self.assertTrue(self.controller._state()["system_awake"])
        self.controller._stop()
        self.assertEqual(calls, ["申请", "恢复"])
        self.assertFalse(self.controller._state()["system_awake"])

    def test_replay_only_never_opens_camera_or_recorder_and_emits_inference_frame(self):
        from tests.helpers.poses import core

        original = np.zeros((200, 300, 3), dtype=np.uint8)

        class Load:
            is_alive = True

            def start(self):
                pass

            def poll(self):
                return {
                    "ready": True,
                    "frames": 10,
                    "error": "",
                    "video_index": 1,
                    "video_count": 31,
                }

            def take_preview(self):
                return original, [core()]

            def close(self):
                self.is_alive = False

        self.controller._services.load_factory = lambda *args, **kwargs: Load()
        self.controller._dispatch(
            "start", {"replay_only": True, "directory": self.folder / "replay"}
        )
        self.controller._tick()
        self.assertEqual(self.feeds, [])
        self.assertEqual(self.recorders, [])
        self.assertEqual(self.controller._state()["phase"], "running")
        frame = next(value for kind, value in self.events if kind == "frame")
        self.assertTrue(frame.any())
        self.assertFalse(original.any())
        self.assertFalse(any(kind == "inference_frame" for kind, _ in self.events))
        self.controller._dispatch("stop", {})
        self.assertFalse(self.controller._state()["running"])
        self.assertEqual(self.summary()["segments"], [])
        self.assertIn("运行记录已保存", self.summary()["feedback"])

    def _preview_load(self):
        from tests.helpers.poses import core

        class Load:
            is_alive = True

            def __init__(self):
                self.image = np.full((200, 300, 3), 70, dtype=np.uint8)

            def start(self):
                pass

            def poll(self):
                return {
                    "ready": True,
                    "frames": 10,
                    "error": "",
                    "video_index": 1,
                    "video_count": 31,
                }

            def take_preview(self):
                return self.image, [core()]

            def close(self):
                self.is_alive = False

        load = Load()
        self.controller._services.load_factory = lambda *args, **kwargs: load
        return load

    def test_formal_flow_uses_session_scoped_engine_and_original_display_frame(self):
        captured = {}
        image = np.full((200, 300, 3), 77, dtype=np.uint8)

        class FormalLoad:
            is_alive = True

            def start(self):
                pass

            def poll(self):
                return {
                    "ready": True,
                    "frames": 20,
                    "error": "",
                    "rounds_started": 1,
                    "rounds_completed": 0,
                    "round_phase": "running",
                    "input_fps": 50,
                }

            def take_display_frame(self):
                return image

            def close(self):
                self_camera = captured["camera_provider"]()
                if self_camera is None or self_camera.closed:
                    raise AssertionError("正式轮次收尾前摄像头已关闭")
                self.is_alive = False

        load = FormalLoad()

        def factory(video, **kwargs):
            captured.update(video=video, **kwargs)
            return load

        self.controller._services.formal_factory = factory
        self.controller._services.load_factory = lambda *a, **k: self.fail("错误调用旧回放负载")
        self.start(formal_flow=True, inference_video="素材清单.json")
        self.assertEqual(captured["output_dir"], self.controller._output_dir)
        self.assertEqual(captured["data_dir"], self.folder)
        self.assertEqual(captured["video"], "素材清单.json")
        self.assertIs(captured["camera_provider"](), self.feeds[0])
        self.assertEqual(captured["camera_source"], 0)
        self.assertTrue(self.controller._state()["formal_flow"])
        preview = next(value for kind, value in self.events if kind == "inference_frame")
        self.assertIs(preview, image)
        self.events.clear()
        self.clock.now += 0.05
        self.controller._tick()
        self.assertTrue(any(kind == "inference_frame" for kind, _ in self.events))
        self.controller._stop()
        self.assertFalse(load.is_alive)
        self.assertTrue(self.feeds[0].closed)
        self.assertEqual(self.summary()["inference"]["rounds_started"], 1)
        self.assertEqual(self.summary()["saved_segments"], 1)

    def test_formal_flow_rejects_replay_only_without_allocating_resources(self):
        with self.assertRaisesRegex(ValueError, "同时连接摄像头"):
            self.start(formal_flow=True, replay_only=True)
        self.assertFalse(self.controller._running)
        self.assertEqual(self.feeds, [])
        self.assertEqual(self.recorders, [])

    def test_combined_camera_and_annotated_replay_frames_have_independent_throttles(self):
        load = self._preview_load()
        self.start(inference_enabled=True)
        camera = [value for kind, value in self.events if kind == "frame"]
        inference = [value for kind, value in self.events if kind == "inference_frame"]
        self.assertEqual(len(camera), 1)
        self.assertEqual(len(inference), 1)
        self.assertIs(camera[0], self.feeds[0].latest[1])
        self.assertEqual(inference[0].shape, load.image.shape)
        self.assertFalse(np.array_equal(inference[0], load.image))
        self.assertTrue(np.all(load.image == 70))
        self.assertTrue(self.controller._state()["camera_connected"])
        self.events.clear()
        self.controller._tick()
        self.assertFalse(any(kind in {"frame", "inference_frame"} for kind, _ in self.events))
        self.tick(0.21)
        self.assertEqual(sum(kind == "frame" for kind, _ in self.events), 1)
        self.assertEqual(sum(kind == "inference_frame" for kind, _ in self.events), 1)
        self.controller._stop()
        self.assertTrue(self.feeds[0].closed)
        self.assertFalse(load.is_alive)
        self.assertFalse(self.controller._state()["camera_connected"])
        self.assertEqual(self.summary()["saved_segments"], 1)

    def test_combined_replay_preview_continues_during_camera_outage_and_recovers(self):
        load = self._preview_load()
        self.start(inference_enabled=True)
        self.events.clear()
        self.clock.now += 0.21
        self.feeds[0].error = "网络摄像头连接或解码失败，请检查设备和网络。"
        self.controller._tick()
        self.assertTrue(self.controller._running)
        self.assertTrue(load.is_alive)
        self.assertFalse(self.controller._state()["camera_connected"])
        self.assertEqual(sum(kind == "frame" for kind, _ in self.events), 0)
        self.assertEqual(sum(kind == "inference_frame" for kind, _ in self.events), 1)
        self.events.clear()
        self.clock.now += 0.21
        self.controller._tick()
        self.assertEqual(self.controller._disconnects, 1)
        self.assertEqual(sum(kind == "inference_frame" for kind, _ in self.events), 1)
        self.feeds[0].error = ""
        self.events.clear()
        self.tick(0.21, token="recovered-stream")
        self.assertTrue(self.controller._state()["camera_connected"])
        self.assertEqual(self.controller._reconnects, 1)
        self.assertEqual(sum(kind == "frame" for kind, _ in self.events), 1)
        self.assertEqual(sum(kind == "inference_frame" for kind, _ in self.events), 1)

    def test_combined_initial_camera_failure_still_emits_model_preview(self):
        self._preview_load()
        self.controller._dispatch(
            "start", {"source": 0, "directory": self.folder / "combined", "inference_enabled": True}
        )
        self.feeds[0].latest = None
        self.feeds[0].error = "摄像头连接失败"
        self.controller._tick()
        self.assertFalse(self.controller._state()["camera_connected"])
        self.assertTrue(any(kind == "inference_frame" for kind, _ in self.events))
        self.assertFalse(any(kind == "frame" for kind, _ in self.events))

    def test_initial_connection_error_keeps_monitoring_and_writes_heartbeats(self):
        self.start()
        self.feeds[0].latest = None
        self.feeds[0].error = "网络摄像头连接或解码失败，请检查设备和网络。"
        for _ in range(3):
            self.clock.now += 5.1
            self.controller._tick()
        self.assertTrue(self.controller._running)
        self.assertEqual(self.controller._disconnects, 1)
        self.assertGreaterEqual(sum(item["type"] == "heartbeat" for item in self.journal()), 3)

    def test_usb_static_picture_is_written_at_bounded_rate_using_fresh_reception(self):
        class USBRecorder(_Recorder):
            raw_stream = False
            writes = 0

            def set_fps(self, fps):
                self.fps = fps

            def write(self, frame, now, label):
                if self.last_path is None:
                    self.start(now, label)
                self.writes += 1

        recorder = USBRecorder(self.folder / "usb", self.order)
        self.controller._services.recorder = lambda *args, **kwargs: recorder
        self.start()
        self.feeds[0].receive_fps = 50
        self.clock.now += 10
        self.controller._tick()
        self.controller._tick()
        self.assertEqual(recorder.writes, 2)
        self.assertEqual(recorder.fps, 20)
        self.assertEqual(self.controller._disconnects, 0)
        self.controller._stop()
        self.assertTrue(recorder.finished)

    def test_startup_without_enough_disk_does_not_open_camera(self):
        self.free = 500 * 1024**2
        with self.assertRaisesRegex(OSError, "空间不足"):
            self.start()
        self.assertEqual(self.feeds, [])
        self.assertFalse(self.controller._running)

    def test_background_shutdown_saves_and_emits_closed_after_releasing_camera(self):
        ready, closed = Event(), Event()
        observations = []

        def receive(kind, value):
            if kind == "state" and value["phase"] == "recording":
                ready.set()
            if kind == "closed":
                observations.append(all(feed.closed for feed in self.feeds))
                closed.set()

        controller = RecordingTestController(
            receive, self.folder, services=self.controller._services, start_thread=True
        )
        self.addCleanup(controller.close)
        controller.command("start", source=0, directory=self.folder / "threaded")
        self.assertTrue(ready.wait(3))
        controller.close()
        self.assertTrue(closed.wait(3))
        controller._thread.join(1)
        self.assertFalse(controller.is_alive)
        self.assertEqual(observations, [True])
        self.assertTrue((controller._output_dir / "summary.json").is_file())

    def test_overlapping_blocked_finishes_keep_older_writer_busy_after_newer_recovers(self):
        first, second = Event(), Event()
        self.addCleanup(first.set)
        self.addCleanup(second.set)
        factory = self.controller._services.recorder

        def blocked_recorder(*args, **kwargs):
            value = factory(*args, **kwargs)
            value.block = first if len(self.recorders) == 1 else second
            return value

        self.controller._services.recorder = blocked_recorder
        self.controller.FINISH_TIMEOUT = 0.01
        self.start(segment_seconds=1)
        self.clock.now += 1.1
        self.feeds[-1].set_frame()
        with self.assertRaisesRegex(OSError, "收尾超过"):
            self.controller._tick()
        self.controller._stop(error="分段收尾超时")
        pending = list(self.controller._pending_finishes)
        self.assertEqual(len(pending), 2)
        second.set()
        pending[1][0].join(1)
        self.assertFalse(pending[1][0].is_alive())
        self.assertTrue(pending[0][0].is_alive())
        self.assertTrue(self.controller._state()["cleanup_pending"])
        with self.assertRaisesRegex(ValueError, "仍在收尾"):
            self.start()
        self.controller._dispatch("shutdown", {})
        self.assertFalse(self.controller._closed)
        first.set()
        pending[0][0].join(1)
        self.controller._tick()
        self.assertFalse(self.controller._state()["cleanup_pending"])
        self.assertTrue(self.controller._closed)

    def test_rtsp_old_received_time_triggers_timeout_even_if_decoder_finishes_old_frames(self):
        self.start(source="rtsp://192.0.2.1/live")
        self.feeds[0].receive_fps = 10
        self.clock.now += 3.1
        self.controller._tick()
        self.assertEqual(self.controller._disconnects, 1)
        self.assertTrue(self.feeds[0].closed)

    def test_camera_cleanup_error_does_not_skip_model_and_power_cleanup(self):
        class Load:
            is_alive = True

            def start(self):
                pass

            def poll(self):
                return {"error": ""}

            def close(self):
                self.is_alive = False

        load = Load()
        self.controller._services.load_factory = lambda *args, **kwargs: load
        self.start(inference_enabled=True)

        def fail_close(*args):
            raise OSError("摄像头关闭失败")

        self.feeds[0].__exit__ = fail_close
        with self.assertLogs("sport_vision.client", level="ERROR"):
            self.controller._stop()
        self.assertFalse(load.is_alive)
        self.assertFalse(self.controller._state()["system_awake"])
        self.assertEqual(self.controller._phase, "error")

    def test_stop_during_source_failure_does_not_claim_recording_was_saved(self):
        self.start()
        self.recorders[0].error = "摄像头视频流已中断，本轮原始录像未完整保存，请重新测试。"
        self.controller._stop()
        summary = self.summary()
        self.assertEqual(summary["phase"], "error")
        self.assertEqual(summary["saved_segments"], 0)
        self.assertEqual(summary["failed_segments"], 1)
        self.assertFalse(summary["segments"][-1]["saved"])
        self.assertIn("未完整保存", summary["feedback"])
        self.assertNotIn("文件已保存", summary["feedback"])


if __name__ == "__main__":
    unittest.main()
