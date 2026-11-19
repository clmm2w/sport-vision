"""用本地视频和可控识别边界验证回放压力，不连接摄像头。"""

from collections import deque
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import monotonic, sleep
from types import SimpleNamespace
import unittest

import av

from sport_vision.application.recording_test_load import (
    ReplayInferenceLoad,
    ReplayInferenceServices,
)
from sport_vision.vision.pose_worker import PoseResult
from tests.helpers.videos import make_video


class _QueuedWorker:
    def __init__(self, model, **options):
        self.model, self.options = model, options
        self.calls = []
        self.results = deque()
        self.closed = False
        self.error = None

    def __enter__(self):
        return self

    @property
    def stats(self):
        return dict(generation=0, backend=dict(provider="TestExecutionProvider", device="测试设备"))

    def submit(self, frame, timestamp_ms):
        self.calls.append(timestamp_ms)
        request_id = len(self.calls)
        now = monotonic()
        self.results.append(
            PoseResult(request_id, 0, frame, timestamp_ms, None, [[1]], self.error, now, now, now)
        )
        return request_id

    def take_result(self):
        return self.results.popleft() if self.results else None

    def close(self):
        self.closed = True


class ReplayInferenceTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.video = self.directory / "exercise.mp4"
        make_video(self.video)
        self.model = self.directory / "model.task"
        self.model.touch()
        self.workers = []

    def _factory(self, model, **options):
        worker = _QueuedWorker(model, **options)
        self.workers.append(worker)
        return worker

    def _load(self, video=None, *, worker_factory=None):
        load = ReplayInferenceLoad(
            video,
            data_dir=self.directory,
            services=ReplayInferenceServices(
                worker_factory=worker_factory or self._factory, model=self.model
            ),
        )
        self.addCleanup(load.close)
        return load

    def _wait(self, predicate, timeout=4):
        deadline = monotonic() + timeout
        while monotonic() < deadline:
            value = predicate()
            if value:
                return value
            sleep(0.005)
        self.fail("回放推理未在预期时间内到达目标状态")

    def test_replays_real_video_frames_with_monotonic_timestamps_and_actual_backend(self):
        load = self._load(self.video)
        started = monotonic()
        load.start()
        self.assertLess(monotonic() - started, 0.2)
        self._wait(lambda: load.poll()["loops"] >= 1 and load.poll()["frames"] >= 35)
        state = load.poll()
        self.assertTrue(state["ready"])
        self.assertEqual(state["backend"], "TestExecutionProvider")
        self.assertEqual(state["device"], "测试设备")
        self.assertEqual(state["video"], str(self.video.resolve()))
        self.assertEqual(state["detected_frames"], state["frames"])
        self.assertGreater(state["fps"], 0)
        self.assertLessEqual(state["fps"], 55)
        worker = self.workers[0]
        self.assertEqual(worker.options, {"situp_candidates": True, "_max_side": 960})
        self.assertEqual(worker.calls, sorted(set(worker.calls)))
        self.assertGreater(worker.calls[32], worker.calls[31])
        load.close()
        self.assertFalse(load.is_alive)
        self.assertTrue(worker.closed)
        self.assertEqual(load.poll()["fps"], 0)
        self.assertFalse((self.directory / "records.sqlite3").exists())

    def test_missing_material_does_not_create_a_model_or_results_database(self):
        load = self._load()
        with self.assertLogs("sport_vision.client", level="ERROR"):
            load.start()
            self._wait(lambda: not load.is_alive)
        self.assertIn("没有可用的运动录像", load.poll()["error"])
        self.assertFalse(load.poll()["ready"])
        self.assertEqual(self.workers, [])
        self.assertFalse((self.directory / "records.sqlite3").exists())

    def test_material_decode_limits_bgr_size_and_preserves_aspect_ratio(self):
        for width, height, expected in (
            (2560, 1440, (540, 960, 3)),
            (1080, 1920, (960, 540, 3)),
            (160, 96, (96, 160, 3)),
        ):
            with self.subTest(size=(width, height)):
                frame = av.VideoFrame(width, height, "yuv420p")
                source = SimpleNamespace(
                    streams=SimpleNamespace(
                        video=[SimpleNamespace(codec_context=SimpleNamespace(), average_rate=50)]
                    ),
                    decode=lambda **kwargs: iter([frame]),
                )
                load = self._load(self.video)
                load._services.open_video = lambda path: nullcontext(source)
                frames = list(load._video_frames(self.video))
                self.assertEqual(len(frames), 1)
                self.assertEqual(frames[0][0].shape, expected)
                self.assertEqual(frames[0][1], 50)

    def test_playlist_cycles_all_videos_in_order_with_one_worker_until_stopped(self):
        second = self.directory / "second.mp4"
        make_video(second)
        manifest = self.directory / "playlist.json"
        manifest.write_text(
            json.dumps({"label": "三百人测试班", "videos": [self.video.name, second.name]}),
            encoding="utf-8",
        )
        load = self._load(manifest)
        opened = []

        def open_video(path):
            opened.append(Path(path))
            return av.open(path)

        load._services.open_video = open_video
        load.start()
        self._wait(lambda: load.poll()["loops"] >= 2, timeout=5)
        state = load.poll()
        self.assertTrue(load.is_alive)
        self.assertEqual(state["playlist_label"], "三百人测试班")
        self.assertEqual(state["video_count"], 2)
        self.assertEqual(state["videos"], [str(self.video), str(second)])
        self.assertGreaterEqual(state["clips_completed"], 4)
        self.assertGreaterEqual(state["frames"], 128)
        self.assertEqual(opened[:6], [self.video, second, self.video, second, self.video, second])
        self.assertEqual(len(self.workers), 1)
        self.assertEqual(self.workers[0].calls, sorted(set(self.workers[0].calls)))
        # 返回的清单不可用于修改后台状态。
        state["videos"].clear()
        self.assertEqual(len(load.poll()["videos"]), 2)
        load.close()
        self.assertFalse(load.is_alive)
        self.assertEqual(load.poll()["error"], "")

    def test_playlist_skips_missing_or_unreadable_files_and_resolves_relative_paths(self):
        broken = self.directory / "broken.mp4"
        broken.write_bytes(b"not-a-video")
        manifest = self.directory / "playlist.json"
        manifest.write_text(
            json.dumps({"videos": ["missing.mp4", broken.name, self.video.name]}),
            encoding="utf-8",
        )
        load = self._load(manifest)
        with self.assertLogs("sport_vision.client", level="WARNING") as captured:
            load.start()
            self._wait(lambda: load.poll()["ready"])
        self.assertEqual(load.poll()["video_count"], 1)
        self.assertEqual(load.poll()["videos"], [str(self.video)])
        self.assertIn("不存在", "\n".join(captured.output))
        self.assertIn("InvalidDataError", "\n".join(captured.output))

    def test_playlist_rejects_network_sources_without_logging_credentials(self):
        manifest = self.directory / "playlist.json"
        manifest.write_text(
            json.dumps({"videos": ["rtsp://private-user:private-password@192.0.2.1/video"]}),
            encoding="utf-8",
        )
        load = self._load(manifest)
        with self.assertLogs("sport_vision.client", level="ERROR") as captured:
            load.start()
            self._wait(lambda: not load.is_alive)
        self.assertIn("不支持网络地址", load.poll()["error"])
        self.assertNotIn("private-password", "\n".join(captured.output))
        self.assertEqual(self.workers, [])

    def test_playlist_with_no_valid_videos_stops_before_creating_model(self):
        manifest = self.directory / "playlist.json"
        manifest.write_text(json.dumps({"videos": ["missing.mp4"]}), encoding="utf-8")
        load = self._load(manifest)
        with self.assertLogs("sport_vision.client", level="WARNING"):
            load.start()
            self._wait(lambda: not load.is_alive)
        self.assertIn("没有可用的运动录像", load.poll()["error"])
        self.assertEqual(self.workers, [])

    def test_playlist_does_not_treat_model_error_as_bad_material(self):
        manifest = self.directory / "playlist.json"
        manifest.write_text(json.dumps({"videos": [str(self.video)]}), encoding="utf-8")

        def failing(model, **options):
            worker = self._factory(model, **options)
            worker.error = RuntimeError("模型已退出")
            return worker

        load = self._load(manifest, worker_factory=failing)
        with self.assertLogs("sport_vision.client", level="ERROR"):
            load.start()
            self._wait(lambda: not load.is_alive)
        self.assertIn("模型已退出", load.poll()["error"])
        self.assertEqual(load.poll()["loops"], 0)
        self.assertTrue(self.workers[0].closed)

    def test_playlist_all_sources_failing_during_playback_does_not_busy_loop(self):
        manifest = self.directory / "playlist.json"
        manifest.write_text(json.dumps({"videos": [str(self.video)]}), encoding="utf-8")
        load = self._load(manifest)
        calls = []

        def open_video(path):
            calls.append(path)
            if len(calls) > 1:
                raise av.error.InvalidDataError(1094995529, "模拟素材在读取时损坏")
            return av.open(path)

        load._services.open_video = open_video
        with self.assertLogs("sport_vision.client", level="WARNING"):
            load.start()
            self._wait(lambda: not load.is_alive)
        self.assertIn("推理素材没有可用画面", load.poll()["error"])
        self.assertEqual(len(calls), 2)
        self.assertEqual(load.poll()["frames"], 0)
        self.assertTrue(self.workers[0].closed)

    def test_explicit_unreadable_file_does_not_silently_switch_material(self):
        broken = self.directory / "broken.mp4"
        broken.write_bytes(b"not-a-video")
        load = self._load(broken)
        with self.assertLogs("sport_vision.client", level="ERROR") as logs:
            load.start()
            self._wait(lambda: not load.is_alive)
        self.assertIn("无法读取所选推理素材", load.poll()["error"])
        self.assertIn("InvalidDataError", "\n".join(logs.output))
        self.assertEqual(self.workers, [])

    def test_prefers_saved_attempts_read_only_and_skips_bad_latest_material(self):
        database = self.directory / "records.sqlite3"
        broken = self.directory / "broken.mp4"
        broken.write_bytes(b"not-a-video")
        with sqlite3.connect(database) as db:
            db.execute(
                "CREATE TABLE client_attempts(video_path TEXT, video_error TEXT, finished_at TEXT, "
                "started_at TEXT, count INTEGER)"
            )
            db.executemany(
                "INSERT INTO client_attempts VALUES(?,?,?,?,?)",
                [
                    (str(self.video), "", "2026-11-09T10:00", "2026-11-09T09:59", 3),
                    (str(broken), "", "2026-11-09T11:00", "2026-11-09T10:59", 3),
                ],
            )
        db.close()
        checksum = hashlib.sha256(database.read_bytes()).hexdigest()
        load = self._load()
        with self.assertLogs("sport_vision.client", level="WARNING"):
            load.start()
            self._wait(lambda: load.poll()["ready"])
        load.close()
        self.assertEqual(load.poll()["video"], str(self.video.resolve()))
        self.assertEqual(hashlib.sha256(database.read_bytes()).hexdigest(), checksum)

    def test_worker_error_is_recorded_and_worker_is_closed(self):
        def failing(model, **options):
            worker = self._factory(model, **options)
            worker.error = RuntimeError("真实模型测试错误 rtsp://user:private@192.0.2.1/live")
            return worker

        load = self._load(self.video, worker_factory=failing)
        with self.assertLogs("sport_vision.client", level="ERROR") as logs:
            load.start()
            self._wait(lambda: not load.is_alive)
        self.assertIn("真实模型测试错误", load.poll()["error"])
        self.assertNotIn("private", load.poll()["error"])
        self.assertNotIn("private", "\n".join(logs.output))
        self.assertEqual(load.poll()["frames"], 0)
        self.assertTrue(self.workers[0].closed)

    def test_stop_cancels_waiting_result_without_waiting_for_timeout(self):
        class WaitingWorker(_QueuedWorker):
            def submit(self, frame, timestamp_ms):
                self.calls.append(timestamp_ms)
                return len(self.calls)

        def waiting(model, **options):
            worker = WaitingWorker(model, **options)
            self.workers.append(worker)
            return worker

        load = self._load(self.video, worker_factory=waiting)
        load.start()
        self._wait(lambda: self.workers and self.workers[0].calls)
        started = monotonic()
        load.close()
        self.assertLess(monotonic() - started, 0.3)
        self.assertFalse(load.is_alive)
        self.assertTrue(self.workers[0].closed)
        self.assertEqual(load.poll()["error"], "")

    def test_unstopped_worker_is_reported_as_still_alive(self):
        gate = Event()

        class StuckCloseWorker(_QueuedWorker):
            def __init__(self, model, **options):
                super().__init__(model, **options)
                self._thread = Thread(target=gate.wait, daemon=True)
                self._thread.start()

        load = self._load(self.video, worker_factory=StuckCloseWorker)
        try:
            load.start()
            self._wait(lambda: load.poll()["ready"])
            with self.assertLogs("sport_vision.client", level="ERROR"):
                load.close()
            self.assertTrue(load.is_alive)
            self.assertIn("未能及时停止", load.poll()["error"])
        finally:
            gate.set()
            self._wait(lambda: not load.is_alive)


if __name__ == "__main__":
    unittest.main()
