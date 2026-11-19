"""不连接现场设备，验证正式单人计时、计数、保存、换轮和实时积压。"""

from collections import deque
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from sport_vision.application.controller import ControllerServices, StationController
from sport_vision.application.recording_test_formal import (
    FormalPressureLoad,
    FormalPressureServices,
    _CameraRoundRecording,
)
from sport_vision.camera.camera_frames import CameraFrame
from sport_vision.storage.client_records import ClientRecords
from sport_vision.vision.pose_worker import PoseResult
from tests.helpers.poses import core


class _Clock:
    now = 100.0

    def __call__(self):
        return self.now


class _Feed:
    error = ""
    fps = receive_fps = 50.0
    is_alive = False

    def __init__(self, playlist, *, clock):
        self.playlist, self.clock = playlist, clock
        self.sequence = 0
        self.closed = False
        self.emit()

    def emit(self, skipped=0):
        self.sequence += skipped + 1
        self.latest = CameraFrame(
            self.clock(),
            np.zeros((200, 300, 3), dtype=np.uint8),
            received_at=self.clock(),
            stream_id="素材流",
            sequence=self.sequence,
            source_pts=self.sequence,
            time_base=(1, 50),
        )

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.closed = True

    @property
    def stats(self):
        return dict(
            source_frames=self.sequence,
            source_emitted=self.sequence,
            source_skipped=0,
            source_fps=50.0,
            video=str(self.playlist[0]),
            video_index=1,
            loops=0,
        )


class _Worker:
    def __init__(self, *args, **kwargs):
        self.options = kwargs
        self.generation = self.submitted = self.completed = self.skipped = 0
        self.pending = None
        self.results = deque()
        self.closed = False

    def __enter__(self):
        return self

    @property
    def stats(self):
        return dict(
            generation=self.generation,
            submitted=self.submitted,
            completed=self.completed,
            skipped=self.skipped,
            backend=dict(provider="测试推理后端", device="测试设备"),
        )

    def submit(self, frame, timestamp_ms, *, metadata):
        self.submitted += 1
        self.skipped += self.pending is not None
        self.pending = (frame, timestamp_ms, metadata)

    def complete(self, poses=None, *, error=None):
        frame, timestamp_ms, sample = self.pending
        self.pending = None
        self.completed += 1
        self.results.append(
            PoseResult(
                self.submitted,
                self.generation,
                frame,
                timestamp_ms,
                sample,
                poses or [],
                error,
                sample[0],
                sample[0],
                sample[0],
            )
        )

    def take_result(self):
        return self.results.popleft() if self.results else None

    def pending_before(self, timestamp_ms):
        return self.pending is not None

    def flush(self, *, reset_model=True):
        self.generation += 1
        self.pending = None
        self.results.clear()

    def close(self):
        self.closed = True
        self.flush()


class _Recorder:
    raw_stream = True
    error = ""

    def __init__(self, directory, **kwargs):
        self.directory = Path(directory)
        self.last_path = self.last_saved_path = None
        self.finished = False
        self.notes = []

    def start(self, captured_at, label):
        self.last_path = self.directory / "original.mp4"

    def note(self, captured_at, lines, **fields):
        self.notes.append(fields)

    def finish(self):
        self.finished = True
        if not self.error:
            self.last_saved_path = self.last_path


class FormalPressureLoadTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.clock = _Clock()
        self.recorders = []
        self.loads = []
        model = self.directory / "model.task"
        model.touch()
        self.enterContext(patch("sport_vision.application.controller.DEFAULT_MODEL", model))
        self.overlays = self.enterContext(patch("sport_vision.application.controller.draw_overlay"))
        videos = [self.directory / f"录像-{index}.mp4" for index in range(31)]
        selector = SimpleNamespace(
            _choose_videos=lambda: videos,
            poll=lambda: dict(
                video=str(videos[0]),
                videos=list(map(str, videos)),
                playlist_label="300人班级",
                video_count=31,
            ),
        )
        self.enterContext(
            patch(
                "sport_vision.application.recording_test_formal.ReplayInferenceLoad",
                return_value=selector,
            )
        )
        self.addCleanup(self._cleanup)

    def _cleanup(self):
        for load in self.loads:
            load._stop.set()
            load._shutdown()

    def _recorder(self, directory, **kwargs):
        recorder = _Recorder(directory, **kwargs)
        self.recorders.append(recorder)
        return recorder

    def _load(self, *, recorder=None, records_factory=ClientRecords, open_now=True):
        services = FormalPressureServices(
            clock=self.clock,
            feed_factory=_Feed,
            records_factory=records_factory,
            controller_services=ControllerServices(
                situp_worker=_Worker,
                recorder=recorder or self._recorder,
            ),
        )
        load = FormalPressureLoad(
            data_dir=self.directory / "学生数据",
            output_dir=self.directory / "测试会话",
            services=services,
        )
        self.loads.append(load)
        if open_now:
            load._open()
        return load

    def _infer(self, load, *, after=0.02, poses=None):
        self.clock.now += after
        load._feed.emit()
        load._tick()
        worker = load._station._worker
        if worker.pending is not None:
            worker.complete(poses)
            load._tick()

    def _prepare(self, load):
        load._tick()
        load._station._worker.complete()
        load._tick()
        self.assertEqual(load.poll()["rounds_started"], 1)

    def test_inherits_formal_full_single_flow_counts_saves_and_starts_next(self):
        load = self._load()
        station = load._station
        self.assertFalse(station._managed)
        self.assertTrue(station._worker.options["situp_candidates"])
        self.assertEqual(station._worker.options["_max_side"], 960)
        for method in ("_prepare", "_consume", "_finish", "_next", "_checkpoint"):
            self.assertIs(getattr(type(station), method), getattr(StationController, method))
        self._prepare(load)
        start = self.clock.now
        self.assertEqual(station._session.deadline, start + 65)
        self.assertEqual(load.poll()["round_phase"], "prep")
        self.assertIsNone(load.poll()["count"])
        self._infer(load, after=5.01, poses=[core()])
        self.assertEqual(load.poll()["round_phase"], "running")
        for _ in range(5):
            self._infer(load, after=0.1, poses=[core()])
        self._infer(load, after=0.1, poses=[core(up=True)])
        self._infer(load, after=0.1, poses=[core(up=True)])
        self._infer(load, after=0.1, poses=[core()])
        self.assertEqual(load.poll()["count"], 1)
        self.clock.now = start + 65.8
        load._feed.emit()
        load._tick()
        saved = [row for row in station._records.list_attempts() if row["finished_at"]]
        self.assertEqual(len(saved), 1)
        self.assertEqual(saved[0]["count"], 1)
        self.assertEqual(saved[0]["elapsed"], 60)
        self.assertEqual(saved[0]["end_reason"], "completed")
        self.assertEqual(load.poll()["rounds_completed"], 1)
        self.assertEqual(load.poll()["last_round_recording_status"], "saved")
        self.assertTrue(self.recorders[0].finished)
        self.assertTrue(self.overlays.called)
        preview = load.take_display_frame()
        self.assertEqual(preview.shape, (200, 300, 3))
        self.assertIsNone(load.take_display_frame())
        self.assertEqual(Path(load.poll()["records_path"]), load.output_dir / "records.sqlite3")
        self.assertFalse((self.directory / "学生数据").exists())
        self._infer(load)
        self.assertEqual(load.poll()["rounds_started"], 2)
        self.assertEqual(load.poll()["video_count"], 31)
        self.assertNotEqual(self.recorders[0].directory, self.recorders[1].directory)

    def test_slow_inference_replaces_pending_without_slowing_input_or_round_clock(self):
        load = self._load()
        self._prepare(load)
        before = load.poll()
        start = self.clock.now
        for _ in range(100):
            self.clock.now += 0.02
            load._feed.emit()
            load._tick()
        state = load.poll()
        self.assertEqual(state["input_frames"] - before["input_frames"], 100)
        self.assertEqual(state["submitted"] - before["submitted"], 100)
        self.assertEqual(state["frames"], before["frames"])
        self.assertGreaterEqual(state["skipped"], 99)
        self.assertEqual(state["input_skipped"], 0)
        self.clock.now = start + 65.8
        load._feed.emit()
        load._tick()
        self.assertEqual(load.poll()["rounds_completed"], 1)
        saved = next(row for row in load._station._records.list_attempts() if row["finished_at"])
        self.assertEqual(saved["elapsed"], 60)
        self.assertTrue(saved["review_reasons"])

    def test_missing_camera_saves_honest_video_failure_and_continues(self):
        load = self._load()
        load._station._services.recorder = load._record_camera
        self._prepare(load)
        self.assertEqual(load.poll()["round_recording_status"], "failed")
        self.clock.now += 65.8
        load._feed.emit()
        load._tick()
        state = load.poll()
        self.assertEqual(state["rounds_completed"], 1)
        self.assertEqual(state["round_video_errors"], 1)
        self.assertIn("实时摄像头尚未连接", state["last_round_video_error"])
        self.assertEqual(state["last_round_recording_status"], "failed")
        saved = next(row for row in load._station._records.list_attempts() if row["finished_at"])
        self.assertIsNone(saved["video_path"])
        self.assertTrue(saved["video_error"])
        self._infer(load)
        self.assertEqual(load.poll()["rounds_started"], 2)

    def test_camera_proxy_uses_physical_source_and_keeps_timestamps_separate(self):
        load = self._load()
        self.assertEqual(load.poll()["round_video_mode"], "摄像头录像")
        camera = SimpleNamespace(latest=load._feed.latest, fps=25)
        load._camera_provider = lambda: camera
        load._camera_source = "rtsp://camera.local/stream"
        raw = Mock(error="", raw_stream=True)
        with patch(
            "sport_vision.application.recording_test_formal.camera_recording",
            return_value=raw,
        ) as factory:
            proxy = load._record_camera(self.directory)
        self.assertIsInstance(proxy, _CameraRoundRecording)
        self.assertEqual(load.poll()["round_video_mode"], "摄像头原码流")
        factory.assert_called_once_with(
            self.directory,
            source="rtsp://camera.local/stream",
            camera=camera,
        )
        proxy.note(
            123,
            ["测试"],
            frame=load._feed.latest,
            source_pts=12,
            time_base=(1, 50),
            stream_id="素材流",
        )
        raw.note.assert_called_once_with(123, ["测试"], inference_source="playlist", frame=None)
        proxy.set_fps(50)
        raw.set_fps.assert_called_once_with(25)
        proxy.write(None, 999)
        proxy.write(None, 999)
        raw.write.assert_called_once()
        self.assertIs(raw.write.call_args.args[0], camera.latest[1])
        self.assertEqual(raw.write.call_args.args[1], camera.latest[0])

    def test_usb_camera_recording_label_does_not_claim_original_stream(self):
        load = self._load()
        load._camera_provider = lambda: SimpleNamespace(latest=load._feed.latest, fps=25)
        load._camera_source = 0
        with patch(
            "sport_vision.application.recording_test_formal.camera_recording",
            return_value=Mock(raw_stream=False, error=""),
        ):
            load._record_camera(self.directory)
        self.assertEqual(load.poll()["round_video_mode"], "摄像头画面录像")

    def test_formal_initialization_timeout_is_reported_without_retry_and_redacted(self):
        load = self._load()
        load._tick()
        worker = load._station._worker
        worker.complete(
            error=TimeoutError(
                "姿态识别初始化超时（5.0秒）：rtsp://admin:secret@camera.local/stream?token=private"
            )
        )
        with self.assertRaisesRegex(RuntimeError, "姿态识别初始化超时") as failure:
            load._tick()
        load._failure(failure.exception)
        state = load.poll()
        self.assertIn("姿态识别初始化超时", state["error"])
        self.assertIn("姿态识别初始化超时", state["last_formal_error"])
        for field in ("error", "last_formal_error"):
            self.assertNotIn("admin:secret", state[field])
            self.assertNotIn("token=private", state[field])
        self.assertTrue(worker.closed)
        self.assertIsNone(load._station._worker)
        self.assertEqual(state["rounds_started"], 0)
        self.assertEqual(state["rounds_completed"], 0)
        self.assertEqual(load._station._records.list_attempts(), [])
        with self.assertRaisesRegex(RuntimeError, "姿态识别初始化超时"):
            load._tick()
        self.assertEqual(len(load._owned_workers), 1)

    def test_finished_round_retains_stuck_writer_and_blocks_next_round(self):
        alive = True

        def recorder(directory, **kwargs):
            resource = self._recorder(directory, **kwargs)
            resource._thread = SimpleNamespace(is_alive=lambda: alive)
            return resource

        load = self._load(recorder=recorder)
        self._prepare(load)
        self.clock.now += 65.8
        load._feed.emit()
        with self.assertRaisesRegex(RuntimeError, "录像后台尚未退出"):
            load._tick()
        self.assertIsNone(load._station._recorder)
        self.assertEqual(load.poll()["rounds_completed"], 1)
        self.assertEqual(load.poll()["rounds_started"], 1)
        load._shutdown()
        self.assertTrue(load.is_alive)
        alive = False
        self.assertFalse(load.is_alive)

    def test_final_record_failure_prevents_next_round_and_remains_recoverable(self):
        class FailedFinalRecords(ClientRecords):
            def finish(self, *args, **kwargs):
                raise OSError("测试成绩磁盘已满")

        load = self._load(records_factory=FailedFinalRecords)
        self._prepare(load)
        self.clock.now += 65.8
        load._feed.emit()
        with self.assertRaisesRegex(RuntimeError, "记录保存失败"):
            load._tick()
        self.assertEqual(load.poll()["round_record_status"], "failed")
        self.assertEqual(load.poll()["rounds_completed"], 0)
        self.assertEqual(load.poll()["rounds_started"], 1)
        self.assertIsNotNone(load._station._final_payload)
        # 同一正式保存入口可以在磁盘恢复后重试，不另建一份虚假结果。
        load._station._records.finish = lambda attempt_id, **fields: ClientRecords.finish(
            load._station._records,
            attempt_id,
            **fields,
        )
        load._station._save_final()
        self.assertEqual(load.poll()["rounds_completed"], 1)
        self.assertEqual(load._station._records.list_attempts()[0]["elapsed"], 60)

    def test_start_poll_and_close_are_bounded_and_do_not_claim_pending_thread_exited(self):
        load = self._load(open_now=False)
        entered, release = Event(), Event()

        def blocked_feed(**kwargs):
            entered.set()
            release.wait(2)
            return _Feed(**kwargs)

        load._services.feed_factory = blocked_feed
        load.STOP_SECONDS = 0.01
        began = monotonic()
        load.start()
        self.assertLess(monotonic() - began, 0.1)
        self.assertTrue(entered.wait(1))
        began = monotonic()
        self.assertTrue(load.poll()["running"])
        load.close()
        self.assertLess(monotonic() - began, 0.2)
        self.assertTrue(load.is_alive)
        self.assertTrue(load.poll()["error"])
        release.set()
        load._thread.join(2)
        self.assertFalse(load.is_alive)
        self.assertFalse(load.poll()["running"])
        self.assertTrue(load._feed.closed)
        self.assertTrue(load._retained_worker.closed)


if __name__ == "__main__":
    unittest.main()
