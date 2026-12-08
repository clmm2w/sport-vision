"""不连接设备，验证真实运动状态机与客户端控制、保存和收尾的配合。"""

from collections import deque
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from sport_vision.application.controller import (
    CommandRejected,
    ControllerServices,
    StationController,
)
from sport_vision.application.situp_camera import CameraAttempt
from sport_vision.camera.camera_frames import CameraFrame
from sport_vision.exercises.pullup_session import Observation
from sport_vision.exercises.situp_counter import Landmark
from sport_vision.storage.client_records import ClientRecords
from sport_vision.vision.pose_worker import PoseResult
from tests.helpers.poses import core, pose


_RAISED = Observation(present=True, occupied=True, raised=True, target_id=1)
_READY = Observation(
    present=True, occupied=True, valid=True, hanging=True, bottom=True, target_id=1
)
_TOP = replace(_READY, hanging=False, bottom=False, top=True)
_RELEASED = Observation(present=True, occupied=True, released=True, target_id=1)


class _Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


class _Feed:
    def __init__(self, source, **kwargs) -> None:
        self.source = source
        self.options = dict(kwargs)
        self.latest = None
        self.error = ""
        self.fps = 25.0
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *args) -> None:
        self.closed = True


class _Worker:
    def __init__(self, *args, **kwargs) -> None:
        self.options = dict(kwargs)
        self.generation = 0
        self.results = deque()
        self.submissions = []
        self.pending = False
        self.closed = False
        self.bar = SimpleNamespace(failed=False, issue="")

    def __enter__(self):
        return self

    @property
    def stats(self):
        return {"generation": self.generation, "skipped": 0}

    def submit(self, frame, timestamp_ms, *args, **kwargs) -> None:
        self.submissions.append((timestamp_ms, kwargs["metadata"]))

    def take_result(self):
        return self.results.popleft() if self.results else None

    def pending_before(self, timestamp_ms) -> bool:
        return self.pending

    def flush(self, *, reset_model=True) -> None:
        self.generation += 1
        self.results.clear()
        self.pending = False

    def reset(self) -> None:
        self.flush()

    def set_bar(self, line, frame, *, region=None) -> None:
        self.bar.failed = False
        self.flush()

    def invalidate(self, reason) -> None:
        self.bar.failed = True
        self.bar.issue = reason
        self.flush()

    def close(self) -> None:
        self.closed = True
        self.flush()


class _Recorder:
    raw_stream = True

    def __init__(self, directory: Path, **kwargs) -> None:
        self.directory = directory
        self.started = False
        self.finished = False
        self.error = ""
        self.last_path = None
        self.last_saved_path = None
        self.notes = []
        self.fail_start = self.fail_finish = False

    def start(self, timestamp, exercise) -> None:
        if self.fail_start:
            raise OSError("录像启动失败")
        self.started = True
        self.last_path = self.directory / "original.mp4"

    def note(self, timestamp, lines, **kwargs) -> None:
        self.notes.append((timestamp, kwargs))

    def finish(self) -> None:
        self.finished = True
        if self.fail_finish:
            raise OSError("录像磁盘已满")
        if not self.error:
            self.last_saved_path = self.directory / "original.mp4"


class _Speaker:
    def __init__(self) -> None:
        self.busy = False
        self.closed = False
        self.spoken = []

    def play(self, text) -> None:
        self.spoken.append(text)
        self.busy = True

    def stop(self) -> None:
        self.busy = False

    def __exit__(self, *args) -> None:
        self.closed = True
        self.busy = False


class _RecoverableRecords(ClientRecords):
    fail_checkpoint = fail_finish = False

    def checkpoint(self, *args, **kwargs) -> None:
        if self.fail_checkpoint:
            raise OSError("成绩磁盘暂不可用")
        super().checkpoint(*args, **kwargs)

    def finish(self, *args, **kwargs) -> dict:
        if self.fail_finish:
            raise OSError("成绩磁盘暂不可用")
        return super().finish(*args, **kwargs)


class StationControllerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.clock = _Clock()
        self.events = []
        self.recorders = []
        self.speakers = []
        self.sequence = 0
        self.recorder_failure = ""
        model = self.directory / "fake.task"
        model.touch()
        self.enterContext(patch("sport_vision.application.controller.DEFAULT_MODEL", model))
        self.enterContext(patch("sport_vision.application.controller.DEFAULT_FACE_MODEL", model))
        # Exercise the same state machines with a short timed round.
        self.enterContext(
            patch(
                "sport_vision.application.controller.CameraAttempt",
                side_effect=lambda **kwargs: CameraAttempt(
                    prep_seconds=0, test_seconds=1, **kwargs
                ),
            )
        )
        self.overlays = self.enterContext(patch("sport_vision.application.controller.draw_overlay"))
        self.controller = StationController(
            lambda kind, value: self.events.append((kind, value)),
            self.directory / "client",
            services=ControllerServices(
                clock=self.clock,
                feed=_Feed,
                situp_worker=_Worker,
                pullup_worker=_Worker,
                jump_rope_worker=_Worker,
                records=_RecoverableRecords,
                recorder=self._recorder,
                speaker=self._speaker,
            ),
            start_thread=False,
        )
        self.addCleanup(self._cleanup)
        self.controller._initialize()

    def _cleanup(self) -> None:
        self.controller._dispose()
        # The production logger lives until application exit; release it for Windows temp cleanup.
        for handler in list(self.controller._logger.handlers):
            self.controller._logger.removeHandler(handler)
            handler.close()

    def _recorder(self, directory, **kwargs):
        recorder = _Recorder(directory, **kwargs)
        recorder.fail_start = self.recorder_failure == "start"
        recorder.fail_finish = self.recorder_failure == "finish"
        self.recorders.append(recorder)
        return recorder

    def _speaker(self):
        speaker = _Speaker()
        self.speakers.append(speaker)
        return speaker

    def _frame(self, captured=None, *, stream="camera-a", shape=None):
        if shape is None:
            shape = (300, 320, 3) if self.controller._exercise == "jump_rope" else (200, 300, 3)
        self.sequence += 1
        return CameraFrame(
            self.clock.now if captured is None else captured,
            np.zeros(shape, dtype=np.uint8),
            received_at=self.clock.now,
            stream_id=stream,
            sequence=self.sequence,
            source_pts=self.sequence,
            time_base=(1, 25),
        )

    def _result(self, payload=None, *, sample=None, generation=None, error=None):
        worker = self.controller._worker
        sample = sample if sample is not None else self.controller._feed.latest
        if self.controller._exercise == "pullup":
            payload = SimpleNamespace(
                observation=payload or _READY, snapshot=SimpleNamespace(landmarks=core())
            )
        elif payload is None:
            payload = [core()]
        return PoseResult(
            self.sequence,
            worker.generation if generation is None else generation,
            sample[1],
            round((sample[0] - self.controller._origin) * 1000),
            sample,
            payload,
            error,
            self.clock.now,
            self.clock.now,
            self.clock.now,
        )

    def _infer(self, payload=None, *, captured=None, now=None, stream="camera-a") -> None:
        if now is not None:
            self.clock.now = now
        sample = self._frame(captured, stream=stream)
        self.controller._feed.latest = sample
        self.controller._worker.results.append(self._result(payload, sample=sample))
        self.controller._tick()

    def _connect(self, exercise="situp") -> None:
        self.controller._dispatch(
            "connect", {"source": 0, "exercise": exercise, "device_name": "测试机位"}
        )
        self._infer()
        if exercise == "pullup":
            self.controller._dispatch(
                "set_bar", {"line": [20, 30, 200, 30], "region": [10, 10, 210, 180]}
            )
            self._infer(now=self.clock.now + 0.01)
        self.assertTrue(self.controller._model_ready)

    def _prepare(self, exercise="situp", *, speech=False) -> str:
        self._connect(exercise)
        self.controller._dispatch(
            "prepare",
            {
                "student_id": "001",
                "student_name": "小明",
                "speech_enabled": speech,
            },
        )
        return self.controller._attempt["attempt_id"]

    def test_single_station_requests_multiple_situp_candidates_without_resizing_preview(self):
        self._connect()
        self.assertEqual(
            self.controller._worker.options, {"_max_side": 960, "situp_candidates": True}
        )
        self.assertEqual(self.controller._feed.options, {"retry": True, "hardware_decode": True})
        # 推理缩放在工作进程边界完成，单人预览和标杠仍使用原始帧坐标。
        sample = self._frame(shape=(1440, 2560, 3))
        self.controller._feed.latest = sample
        self.controller._tick()
        self.assertIs(self.controller._worker.submissions[-1][1], sample)
        self.assertEqual(self.controller._latest[1].shape, (1440, 2560, 3))
        self.controller._dispatch("set_exercise", {"exercise": "pullup"})
        self.assertEqual(self.controller._worker.options, {})

    def _start_situp(self) -> None:
        origin = self.clock.now
        for index in range(6):
            self._infer([core()], now=origin + index / 10)
        self.assertTrue(self.controller._session_values()["started"])

    def _situp_rep(self) -> None:
        self._infer([core(up=True)], now=self.clock.now + 0.1)
        self._infer([core(up=True)], now=self.clock.now + 0.1)
        self._infer([core()], now=self.clock.now + 0.1)

    def _pullup_frames(self, observation, count) -> None:
        for _ in range(count):
            self._infer(observation, now=self.clock.now + 0.1)

    def _rope_frame(self, captured, *, lift=0, segment=None, holding_rope=False):
        self.clock.now = captured
        sample = self._frame()
        if segment:
            cv2.line(sample[1], *segment, (0, 225, 0), 2)
        if holding_rope:
            points = np.array(
                [(140, 205), (151, 249), (164, 260), (178, 262), (193, 255), (208, 222)],
                dtype=np.int32,
            )
            cv2.polylines(sample[1], [points], False, (0, 225, 0), 2)
        pose = [Landmark(160, 50, 1)] * 33
        for index, x, y in (
            (11, 155, 65),
            (12, 165, 65),
            (23, 155, 165),
            (24, 165, 165),
            (29, 149, 258),
            (30, 155, 258),
            (31, 167, 265),
            (32, 169, 265),
        ):
            pose[index] = Landmark(x, y - lift, 1)
        self.controller._feed.latest = sample
        self.controller._tick()
        self.controller._worker.results.append(self._result([pose], sample=sample))
        self.controller._tick()

    def _pass_jump_rope_preflight(self):
        session = self.controller._session
        baseline = self.clock.now
        for ms in range(20, 2501, 20):
            self._rope_frame(baseline + ms / 1000, holding_rope=True)
            if session.phase == "prep":
                return session
        self.fail(f"站稳并手持跳绳后未进入倒数：{session.feedback}")

    def test_jump_rope_waits_for_a_visible_rope_then_starts_countdown_without_a_jump(self):
        attempt_id = self._prepare("jump_rope")
        for ms in range(20, 1501, 20):
            self._rope_frame(100 + ms / 1000)
        session = self.controller._session
        self.assertEqual(session.phase, "waiting")
        self.assertIsNone(session.detected_rope_hue)
        self.assertIn("绳色", self.controller._feedback)

        self._pass_jump_rope_preflight()
        self.controller._publish(force=True)
        state = next(value for kind, value in reversed(self.events) if kind == "state")
        self.assertEqual(state["jump_rope_setup"]["detected_facing"], "right")
        self.assertAlmostEqual(state["jump_rope_setup"]["detected_rope_hue"], 60, delta=3)
        self.assertFalse(state["jump_rope_setup"]["editable"])
        self.assertIsNone(self.controller._records.get(attempt_id)["started_at"])

    def _start_jump_rope(self, voice=None):
        session = self._pass_jump_rope_preflight()
        countdown_at = self.clock.now
        for ms in range(20, 3001, 20):
            if voice is not None:
                voice.busy = False
            self._rope_frame(countdown_at + ms / 1000)
        self.assertAlmostEqual(session.started_at - countdown_at, 3)
        self.assertEqual(session.count, 0)
        return session

    def test_jump_rope_does_not_start_if_inference_stops_just_before_countdown_ends(self):
        attempt_id = self._prepare("jump_rope")
        session = self._pass_jump_rope_preflight()
        countdown_at = self.clock.now
        for ms in range(20, 2981, 20):
            self._rope_frame(countdown_at + ms / 1000)
        controller = self.controller
        self.clock.now = countdown_at + 2.99
        sample = self._frame()
        controller._feed.latest = sample
        controller._worker.results.append(
            self._result(sample=sample, error=RuntimeError("模拟中断"))
        )
        controller._tick()
        self.clock.now = countdown_at + 3.01
        controller._tick()
        self.assertIsNone(session.started_at)
        self.assertEqual(session.phase, "waiting")
        self.assertIn("姿态识别已停止", controller._feedback)
        self.assertIsNone(controller._records.get(attempt_id)["count"])

    def test_jump_rope_counts_and_archives_on_the_fixed_deadline_after_camera_failure(self):
        attempt_id = self._prepare("jump_rope", speech=True)
        self.assertEqual(self.controller._worker.options, {"num_poses": 2})
        self.assertEqual(self.controller._session_values()["remaining"], 60)
        voice = self.speakers[-1]
        session = self._start_jump_rope(voice)
        self.assertAlmostEqual(session.deadline - session.started_at, 60)
        self.assertEqual(voice.spoken, ["3", "2", "1", "开始"])
        segments = {
            40: ((207, 225), (196, 250)),
            60: ((146, 253), (174, 253)),
            80: ((113, 227), (123, 251)),
        }
        for ms in range(20, 241, 20):
            self._rope_frame(
                session.started_at + ms / 1000,
                lift=20 if 40 <= ms <= 100 else 0,
                segment=segments.get(ms),
            )
        self.assertEqual(self.controller._session_values()["count"], 1)

        self.controller._feed.error = "摄像头已断开"
        self.clock.now = session.deadline
        self.controller._tick()
        record = self.controller._records.get(attempt_id)
        self.assertEqual(
            (record["exercise"], record["count"], record["elapsed"]), ("jump_rope", 1, 60)
        )
        self.assertEqual(record["end_reason"], "completed")
        self.assertIn("摄像头已断开", record["review_reasons"])
        self.assertTrue(self.recorders[-1].finished)
        self.assertTrue(record["video_path"].endswith("original.mp4"))

    def test_cancelled_jump_rope_preparation_saves_without_a_score(self):
        attempt_id = self._prepare("jump_rope")
        self.controller._dispatch("stop", {})
        record = self.controller._records.get(attempt_id)
        self.assertEqual(record["end_reason"], "early_stop")
        self.assertIsNone(record["started_at"])
        self.assertIsNone(record["count"])
        self.assertTrue(self.recorders[-1].finished)

    def test_jump_rope_uses_the_first_stop_time_and_keeps_pre_cutoff_passage(self):
        attempt_id = self._prepare("jump_rope")
        start = self._start_jump_rope().started_at
        self._rope_frame(start + 0.040, lift=20, segment=((207, 225), (196, 250)))
        self._rope_frame(start + 0.060, lift=20, segment=((146, 253), (174, 253)))
        self.controller._dispatch("stop", {"cutoff": start + 0.070})
        self._rope_frame(start + 0.080, lift=20, segment=((113, 227), (123, 251)))
        self._rope_frame(start + 0.100)
        self.controller._dispatch("stop", {"cutoff": start + 0.110})
        self.assertIsNone(self.controller._records.get(attempt_id)["finished_at"])
        self.clock.now = start + 0.430
        self.controller._tick()
        record = self.controller._records.get(attempt_id)
        self.assertEqual(
            (record["count"], record["elapsed"], record["end_reason"]), (1, 0.070, "early_stop")
        )

    def test_pullup_short_cues_and_end_announcement_before_recording_finalizes(self) -> None:
        attempt = self._prepare("pullup", speech=True)
        voice = self.speakers[-1]
        self._pullup_frames(_RAISED, 6)
        self.assertEqual(voice.spoken, ["请双手正握横杠，伸直双臂悬垂"])
        self._pullup_frames(_READY, 9)
        self.assertEqual(voice.spoken[-1], "预备")
        self.assertFalse(self.controller._session_values()["started"])
        voice.busy = False
        self._pullup_frames(_READY, 4)
        self.assertNotIn("开始", voice.spoken)
        self._pullup_frames(_READY, 1)
        self.assertEqual(voice.spoken[-1], "开始")
        self.assertTrue(self.controller._session_values()["started"])

        # A frame that finishes inference after the cue was captured before the cue.
        self._infer(_TOP, captured=self.clock.now - 0.05, now=self.clock.now + 0.05)
        self._pullup_frames(_TOP, 1)
        self.assertEqual(self.controller._session.count, 0)
        self._pullup_frames(_TOP, 1)
        self.assertEqual(self.controller._session.count, 1)
        voice.busy = False
        self.controller._tick()
        self.assertEqual(voice.spoken[-1], "1")

        recorder = self.recorders[-1]
        original_finish = recorder.finish

        def finish():
            self.assertEqual(voice.spoken[-1], "测试结束，本次完成1个引体向上。")
            self.assertIsNone(self.controller._records.get(attempt)["finished_at"])
            original_finish()

        recorder.finish = finish
        self._pullup_frames(_RELEASED, 9)
        self.assertTrue(recorder.finished)
        self.assertEqual(self.controller._records.get(attempt)["end_reason"], "released")

    def test_pullup_calibration_requires_current_frame_and_is_invalidated_as_a_pair(self) -> None:
        self._connect("pullup")
        line = [20, 30, 200, 30]
        region = [10, 10, 210, 180]
        with self.assertRaisesRegex(CommandRejected, "请框选"):
            self.controller._dispatch("set_bar", {"line": line})
        with self.assertRaisesRegex(CommandRejected, "画面已变化"):
            self.controller._dispatch(
                "set_bar",
                {
                    "line": line,
                    "region": region,
                    "frame_context": (self.controller._device_key, "camera-old", 300, 200),
                },
            )
        self.controller._worker.invalidate("摄像头发生移动")
        self._infer(now=self.clock.now + 0.1)
        self.controller._publish(force=True)
        state = next(value for kind, value in reversed(self.events) if kind == "state")
        self.assertTrue(state["bar_required"])
        self.assertIsNone(state["bar_line"])
        self.assertIsNone(state["test_region"])
        self.assertIn("摄像头发生移动", state["feedback"])

    def _stop_and_drain(self) -> None:
        self.controller._dispatch("stop", {})
        self.controller._tick()

    def test_preview_never_counts_or_records_and_preparation_cancel_is_blank(self) -> None:
        self._connect()
        for index in range(6):
            self._infer([core(up=bool(index % 2))], now=self.clock.now + 0.1)
        self.assertEqual(self.controller._records.list_attempts(), [])
        self.assertIsNone(self.controller._session)
        self.assertEqual(self.recorders, [])
        self.controller._dispatch("prepare", {"speech_enabled": False})
        attempt_id = self.controller._attempt["attempt_id"]
        self.assertTrue(self.recorders[-1].started)
        self.assertEqual(
            self.controller._records.get(attempt_id)["video_path"],
            str(self.recorders[-1].last_path),
        )
        self._stop_and_drain()
        record = self.controller._records.get(attempt_id)
        self.assertIsNone(record["count"])
        self.assertIsNone(record["started_at"])
        self.assertTrue(self.recorders[-1].finished)

    def test_confirmed_form_state_is_published_without_a_child_voice(self) -> None:
        from sport_vision.exercises.situp_counter import Landmark

        self._prepare(speech=False)
        self._start_situp()
        bad = core(up=True)
        bad[15] = Landmark(240, 150, 1)
        for _ in range(3):
            self._infer([bad], now=self.clock.now + 0.1)
        self.controller._publish(force=True)
        state = next(value for kind, value in reversed(self.events) if kind == "state")
        self.assertEqual(state["form_warning"]["message"], "未抱头")
        self.assertEqual(state["count"], 0)
        self.assertEqual(self.speakers, [])
        for _ in range(3):
            self._infer([core()], now=self.clock.now + 0.1)
        self.controller._publish(force=True)
        state = next(value for kind, value in reversed(self.events) if kind == "state")
        self.assertIsNone(state["form_warning"])

    def test_situp_starts_with_only_one_ready_athlete_and_saves_their_score(self) -> None:
        attempt_id = self._prepare()
        down, up = core(), core(up=True)
        standing = pose(
            shoulder=(232, 46, 1),
            hip=(232, 118, 1),
            knee=(236, 158, 1),
            ankle=(237, 190, 1),
            ear=(228, 30, 1),
            wrist=(253, 92, 1),
        )
        another_ready_person = core(shift=120)
        for _ in range(6):
            self._infer([standing], now=self.clock.now + 0.1)
        self.assertFalse(self.controller._session_values()["started"])
        for _ in range(6):
            self._infer([another_ready_person, down], now=self.clock.now + 0.1)
        self.assertFalse(self.controller._session_values()["started"])

        for _ in range(6):
            self._infer([standing, down], now=self.clock.now + 0.1)
        self.assertTrue(self.controller._session_values()["started"])
        self._infer([up, standing], now=self.clock.now + 0.1)
        self.assertSequenceEqual(self.overlays.call_args.args[1], up)
        self._infer([standing, up], now=self.clock.now + 0.1)
        self._infer([standing, down], now=self.clock.now + 0.2)
        self._stop_and_drain()

        record = self.controller._records.get(attempt_id)
        self.assertEqual((record["student_id"], record["count"]), ("001", 1))
        self.assertTrue(self.recorders[-1].finished)
        self.assertEqual(record["video_path"], str(self.recorders[-1].last_saved_path))

    def test_situp_drops_an_unfinished_cycle_when_athlete_identity_is_unclear(self) -> None:
        with patch("sport_vision.application.controller.CameraAttempt", side_effect=CameraAttempt):
            attempt_id = self._prepare()
        self.clock.now += 5
        self._start_situp()
        self._situp_rep()
        self.assertEqual(self.controller._session_values()["count"], 1)

        down, up = core(), core(up=True)
        interruptions = {
            "重叠人体": [down, core(shift=4)],
            "运动员离开画面": [core(shift=120)],
        }
        for scene, competing_poses in interruptions.items():
            with self.subTest(scene=scene):
                self._infer([up], now=self.clock.now + 0.1)
                self._infer([up], now=self.clock.now + 0.1)
                self._infer(competing_poses, now=self.clock.now + 0.1)
                self.assertIsNone(self.overlays.call_args.args[1])
                self.assertIn("暂停", self.controller._feedback)
                self.assertEqual(self.controller._session_values()["count"], 1)

                for _ in range(2):
                    self._infer([down], now=self.clock.now + 0.1)
                    self.assertEqual(self.controller._session_values()["count"], 1)

        self._situp_rep()
        self._stop_and_drain()
        record = self.controller._records.get(attempt_id)
        self.assertEqual(record["count"], 2)
        self.assertTrue(record["review_reasons"])

    def test_default_situp_requires_five_second_preparation_and_times_sixty_seconds(self) -> None:
        with patch("sport_vision.application.controller.CameraAttempt", side_effect=CameraAttempt):
            self._prepare()
        self._infer([core()], now=104.9)
        self.assertFalse(self.controller._session_values()["started"])
        self._infer([core()], now=105.0)
        self._infer([core()], now=105.4)
        self.assertTrue(self.controller._session_values()["started"])
        self.assertAlmostEqual(self.controller._session.deadline - self.clock.now, 60)

    def test_countdown_starts_on_clock_without_waiting_for_another_inference(self):
        with patch("sport_vision.application.controller.CameraAttempt", side_effect=CameraAttempt):
            self._prepare(speech=True)
        voice = self.speakers[-1]
        for index in range(1, 50):
            voice.busy = False
            self._infer([core()], now=100 + index / 10)
        self.assertEqual(voice.spoken, ["5", "4", "3", "2", "1"])
        self.assertTrue(self.controller._session.ready)
        voice.busy = False
        self.clock.now = 105
        # 没有新增帧或识别结果，最近的就位确认仍有效。
        self.controller._tick()
        self.assertEqual(voice.spoken, ["5", "4", "3", "2", "1", "开始"])
        self.assertEqual(self.controller._session.deadline, 165)
        self.controller._tick()
        self.assertEqual(voice.spoken.count("开始"), 1)
        self.assertEqual(self.controller._session_values()["count"], 0)

    def test_clock_start_rejects_stale_or_missing_readiness(self):
        with patch("sport_vision.application.controller.CameraAttempt", side_effect=CameraAttempt):
            self._prepare()
        for index in range(1, 40):
            self._infer([core()], now=100 + index / 10)
        self.assertTrue(self.controller._session.ready)
        self.clock.now = 105
        self.controller._feed.latest = self._frame()
        self.controller._tick()
        self.assertFalse(self.controller._session_values()["started"])
        self._infer([], now=105.1)
        self.controller._tick()
        self.assertFalse(self.controller._session_values()["started"])

    def test_clock_start_does_not_use_readiness_after_camera_failure(self):
        with patch("sport_vision.application.controller.CameraAttempt", side_effect=CameraAttempt):
            self._prepare()
        for index in range(1, 50):
            self._infer([core()], now=100 + index / 10)
        self.assertTrue(self.controller._session.ready)
        self.controller._feed.error = "摄像头连接中断"
        self.clock.now = 105
        self.controller._tick()
        self.assertFalse(self.controller._session_values()["started"])

    def test_next_round_reuses_ready_model_and_warm_speech_without_an_extra_frame(self):
        self._prepare(speech=True)
        voice = self.speakers[-1]
        worker = self.controller._worker
        self._stop_and_drain()
        old_result = self._result()
        self.controller._dispatch("next", {})
        self.assertTrue(self.controller._model_ready)
        self.assertTrue(voice.busy)
        self.controller._dispatch("prepare", {"speech_enabled": True, "student_id": "002"})
        self.assertIs(self.controller._worker, worker)
        self.assertEqual(self.speakers, [voice])
        self.assertFalse(voice.closed)
        self.assertEqual(voice.spoken[-1], "5")
        self.controller._consume(old_result, self.clock.now)
        self.assertFalse(self.controller._session_values()["started"])
        self.assertIsNone(self.controller._result_frame)

    def test_connect_prewarms_speech_without_playing_and_prepare_reuses_it(self):
        self.controller._dispatch("connect", {"source": 0, "speech_enabled": True})
        self._infer()
        voice = self.speakers[-1]
        self.assertEqual(voice.spoken, [])
        self.controller._dispatch("prepare", {"speech_enabled": True})
        self.assertEqual(self.speakers, [voice])
        self.assertEqual(voice.spoken, ["5"])

    def test_disabling_speech_on_next_round_stops_previous_result(self):
        self._prepare(speech=True)
        self._stop_and_drain()
        self.controller._dispatch("next", {})
        self.controller._dispatch("prepare", {"speech_enabled": False})
        self.assertFalse(self.speakers[-1].busy)
        self.assertIsNone(self.controller._cues)

    def test_two_exercises_archive_independent_students_counts_and_videos(self) -> None:
        first = self._prepare()
        self._start_situp()
        self._situp_rep()
        self.assertEqual(self.controller._session_values()["count"], 1)
        self._stop_and_drain()
        self.controller._dispatch("next", {})
        self.controller._dispatch("set_exercise", {"exercise": "pullup"})
        self._infer()
        self.controller._dispatch(
            "set_bar", {"line": [20, 30, 200, 30], "region": [10, 10, 210, 180]}
        )
        self._infer(now=self.clock.now + 0.01)
        self.controller._dispatch(
            "prepare", {"student_id": "002", "student_name": "小红", "speech_enabled": False}
        )
        second = self.controller._attempt["attempt_id"]
        self._pullup_frames(_RAISED, 6)
        self._pullup_frames(_READY, 14)
        self.assertEqual(self.controller._session.phase, "running")
        self._infer(_TOP, now=self.clock.now + 0.1)
        self._infer(_TOP, now=self.clock.now + 0.1)
        self.assertEqual(self.controller._session.count, 1)
        for _ in range(10):
            self._infer(_RELEASED, now=self.clock.now + 0.1)
        self.assertEqual(self.controller._phase, "finished")
        records = [self.controller._records.get(attempt) for attempt in (first, second)]
        self.assertEqual([record["student_id"] for record in records], ["001", "002"])
        self.assertEqual([record["exercise"] for record in records], ["situp", "pullup"])
        self.assertEqual([record["count"] for record in records], [1, 1])
        self.assertEqual(records[1]["end_reason"], "released")
        self.assertIn(first, records[0]["video_path"])
        self.assertIn(second, records[1]["video_path"])
        self.assertNotEqual(records[0]["video_path"], records[1]["video_path"])

    def test_predeadline_result_arriving_after_deadline_counts_and_no_new_frame_is_submitted(
        self,
    ) -> None:
        attempt_id = self._prepare()
        self._start_situp()
        deadline = self.controller._session.deadline
        self._infer([core()], now=deadline - 0.45)
        self._infer([core(up=True)], now=deadline - 0.2)
        self.clock.now = deadline - 0.1
        last_sample = self._frame()
        result = self._result([core()], sample=last_sample)
        self.controller._worker.pending = True
        self.clock.now = deadline + 0.05
        self.controller._feed.latest = self._frame()
        before = len(self.controller._worker.submissions)
        self.controller._tick()
        self.assertEqual(len(self.controller._worker.submissions), before)
        self.assertIsNone(self.controller._records.get(attempt_id)["finished_at"])
        self.controller._worker.pending = False
        self.controller._worker.results.append(result)
        self.controller._tick()
        record = self.controller._records.get(attempt_id)
        self.assertEqual(record["count"], 1)
        self.assertEqual(record["end_reason"], "completed")
        self.assertEqual(len(self.controller._worker.submissions), before)

    def test_old_generation_and_stream_cannot_change_count_or_paint_new_frame(self) -> None:
        self._prepare()
        self._start_situp()
        self._infer([core(up=True)], now=self.clock.now + 0.1)
        sample = self.controller._feed.latest
        state_before = self.controller._session_values()
        old_generation = self._result(
            [core(up=True)], generation=self.controller._worker.generation - 1
        )
        self.controller._consume(old_generation, self.clock.now)
        wrong_stream = self._frame(stream="previous-camera")
        self.controller._consume(self._result([core(up=True)], sample=wrong_stream), self.clock.now)
        self.assertEqual(self.controller._session_values()["count"], state_before["count"])
        self.assertIs(self.controller._result_frame, sample)
        self.clock.now += 0.1
        self.controller._feed.latest = self._frame()
        self.controller._tick()
        self.assertIsNone(self.overlays.call_args.args[1])

    def test_failed_record_save_keeps_screen_score_blocks_next_and_retries(self) -> None:
        attempt_id = self._prepare()
        self._start_situp()
        self._situp_rep()
        self.controller._records.fail_finish = True
        self._stop_and_drain()
        self.assertEqual(self.controller._session_values()["count"], 1)
        self.assertEqual(self.controller._record_status, "failed")
        self.assertFalse(self.controller._can_next())
        with self.assertRaisesRegex(ValueError, "重试保存"):
            self.controller._dispatch("next", {})
        self.assertIsNone(self.controller._records.get(attempt_id)["finished_at"])
        self.controller._records.fail_finish = False
        self.controller._dispatch("retry_save", {})
        self.assertEqual(self.controller._records.get(attempt_id)["count"], 1)
        self.controller._dispatch("next", {})
        self.assertIsNone(self.controller._attempt)

    def test_checkpoint_failure_keeps_clock_and_score_until_manual_stop(self) -> None:
        attempt_id = self._prepare()
        self._start_situp()
        self.controller._records.fail_checkpoint = True
        self._situp_rep()
        self.assertTrue(self.controller._active)
        self.assertIsNone(self.controller._records.get(attempt_id)["finished_at"])
        self.assertEqual(self.controller._record_status, "failed")
        self.assertEqual(self.controller._session_values()["count"], 1)
        elapsed = self.controller._session_values()["elapsed"]
        self.clock.now += 0.1
        self.controller._tick()
        self.assertGreater(self.controller._session_values()["elapsed"], elapsed)
        self._stop_and_drain()
        record = self.controller._records.get(attempt_id)
        self.assertEqual(record["end_reason"], "early_stop")
        self.assertEqual(record["count"], 1)
        self.assertIn("测试记录写入失败", record["review_reasons"])

    def test_failed_video_finalization_still_saves_machine_score(self) -> None:
        self.recorder_failure = "finish"
        attempt_id = self._prepare()
        self._start_situp()
        self._situp_rep()
        self._stop_and_drain()
        record = self.controller._records.get(attempt_id)
        self.assertEqual(record["count"], 1)
        self.assertIn("录像磁盘已满", record["video_error"])
        self.assertEqual(self.controller._record_status, "saved")
        self.assertEqual(self.controller._recording_status, "failed")
        self.assertTrue(self.controller._can_next())

    def test_checkpoint_save_can_be_retried_without_ending_active_round(self) -> None:
        attempt_id = self._prepare()
        self._start_situp()
        self.controller._records.fail_checkpoint = True
        self._situp_rep()
        self.assertEqual(self.controller._record_status, "failed")
        deadline = self.controller._session.deadline
        self.controller._records.fail_checkpoint = False
        self.controller._dispatch("retry_save", {})
        self.assertTrue(self.controller._active)
        self.assertEqual(self.controller._record_status, "saved")
        self.assertEqual(self.controller._session.deadline, deadline)
        record = self.controller._records.get(attempt_id)
        self.assertEqual(record["count"], 1)
        self.assertIsNone(record["finished_at"])
        self._stop_and_drain()
        self.assertEqual(self.controller._records.get(attempt_id)["end_reason"], "early_stop")

    def test_failed_video_start_does_not_prevent_test_or_produce_zero_on_cancel(self) -> None:
        self.recorder_failure = "start"
        attempt_id = self._prepare()
        self.assertTrue(self.controller._active)
        self.assertEqual(self.controller._recording_status, "failed")
        self._stop_and_drain()
        record = self.controller._records.get(attempt_id)
        self.assertIsNone(record["count"])
        self.assertIn("录像启动失败", record["video_error"])
        self.assertEqual(self.controller._record_status, "saved")

    def test_unavailable_speech_falls_back_to_screen_and_can_still_cancel(self) -> None:
        self._connect()
        with patch.object(self.controller._services, "speaker", side_effect=OSError("语音不可用")):
            self.controller._dispatch("prepare", {"speech_enabled": True})
        attempt_id = self.controller._attempt["attempt_id"]
        self.assertTrue(self.controller._active)
        self.assertIsNone(self.controller._cues)
        self._stop_and_drain()
        self.assertIsNone(self.controller._records.get(attempt_id)["count"])

    def test_stream_reconnect_keeps_original_deadline_and_discards_old_results(self) -> None:
        attempt_id = self._prepare()
        self._start_situp()
        self._situp_rep()
        deadline = self.controller._session.deadline
        old_result = self._result([core(up=True)])
        self.clock.now += 0.1
        self.controller._feed.latest = self._frame(stream="camera-b")
        self.controller._tick()
        record = self.controller._records.get(attempt_id)
        self.assertEqual(record["count"], 1)
        self.assertIsNone(record["finished_at"])
        self.assertFalse(self.recorders[-1].finished)
        self.assertTrue(self.controller._active)
        self.assertEqual(self.controller._session.deadline, deadline)
        self.controller._consume(old_result, self.clock.now)
        self.assertEqual(self.controller._session_values()["count"], 1)
        self._infer([core(up=True)], now=self.clock.now + 0.1, stream="camera-b")
        self.clock.now = deadline
        self.controller._tick()
        record = self.controller._records.get(attempt_id)
        self.assertEqual(record["end_reason"], "completed")
        self.assertEqual(record["elapsed"], 1)
        self.assertIn("摄像头连接或分辨率已改变", record["review_reasons"])

    def test_stream_failure_logs_once_and_keeps_clock_until_deadline(self) -> None:
        attempt_id = self._prepare()
        self._start_situp()
        self._situp_rep()
        self.controller._feed.diagnostic_snapshot = lambda: {
            "stream_id": "fault-stream",
            "packet_sequence": 234,
            "camera": "rtsp://private-user:p%40ss@192.168.1.20/live?token=private-token",
        }
        self.controller._feed.error = "网络摄像头连接或解码失败，请检查设备和网络。"
        self.controller._feed.latest = None
        self.controller._tick()
        self.controller._tick()
        for handler in self.controller._logger.handlers:
            handler.flush()
        output = (self.controller.data_dir / "logs" / "client.log").read_text(encoding="utf-8")
        self.assertIn(attempt_id, output)
        self.assertIn("fault-stream", output)
        self.assertIn('"packet_sequence": 234', output)
        self.assertIn("网络摄像头连接或解码失败", output)
        self.assertIn("192.168.1.20", output)
        for secret in ("private-user", "p%40ss", "private-token"):
            self.assertNotIn(secret, output)
        self.assertEqual(output.count("测试异常，计时继续"), 1)
        record = self.controller._records.get(attempt_id)
        self.assertEqual(record["count"], 1)
        self.assertIsNone(record["finished_at"])
        self.assertTrue(self.controller._active)
        self.clock.now = self.controller._session.deadline
        self.controller._tick()
        record = self.controller._records.get(attempt_id)
        self.assertEqual(record["end_reason"], "completed")
        self.assertEqual(record["elapsed"], 1)
        self.assertIn("网络摄像头连接或解码失败", "；".join(record["review_reasons"]))
        self.assertEqual(self.controller._record_status, "saved")

    def test_frame_watchdog_logs_last_frame_age_and_attempt(self) -> None:
        with patch("sport_vision.application.controller.CameraAttempt", side_effect=CameraAttempt):
            attempt_id = self._prepare()
        self.clock.now += 5
        self._start_situp()
        deadline = self.controller._session.deadline
        elapsed = self.controller._session_values()["elapsed"]
        self.clock.now += 3.1
        self.controller._tick()
        for handler in self.controller._logger.handlers:
            handler.flush()
        output = (self.controller.data_dir / "logs" / "client.log").read_text(encoding="utf-8")
        self.assertIn("摄像头画面读取超时", output)
        self.assertIn(attempt_id, output)
        self.assertIn('"last_frame_age": 3.1', output)
        self.assertTrue(self.controller._active)
        self.assertIsNone(self.controller._records.get(attempt_id)["finished_at"])
        self.assertAlmostEqual(self.controller._session_values()["elapsed"], elapsed + 3.1)
        self.assertEqual(self.controller._session.deadline, deadline)
        self.clock.now = deadline
        self.controller._tick()
        record = self.controller._records.get(attempt_id)
        self.assertEqual(record["end_reason"], "completed")
        self.assertEqual(record["elapsed"], 60)

    def test_connect_command_cannot_replace_camera_during_active_round(self) -> None:
        self._prepare()
        original = self.controller._feed
        with self.assertRaisesRegex(ValueError, "先结束"):
            self.controller._dispatch("connect", {"source": 1})
        self.assertIs(self.controller._feed, original)
        self.assertFalse(original.closed)

    def test_rejected_commands_in_real_control_thread_do_not_interrupt_active_round(self) -> None:
        attempt_id = self._prepare()
        self._start_situp()
        self._situp_rep()
        rejected = (
            ("prepare", {}),
            ("set_exercise", {"exercise": "pullup"}),
            ("set_bar", {"line": [20, 30, 200, 30]}),
            ("connect", {"source": 1}),
            ("disconnect", {}),
            ("next", {}),
            ("test_speech", {}),
            ("unsupported", {}),
        )
        for name, arguments in rejected:
            self.controller.command(name, **arguments)
        observations = []
        real_tick = self.controller._tick

        def stop_after_rejections() -> None:
            observations.append(
                (self.controller._active, self.controller._session_values()["count"])
            )
            self.controller._dispatch("shutdown", {})
            real_tick()

        with (
            patch.object(self.controller, "_initialize"),
            patch.object(self.controller, "_tick", side_effect=stop_after_rejections),
        ):
            self.controller._thread.start()
            self.controller._thread.join(timeout=3)
        self.assertFalse(self.controller._thread.is_alive())
        self.assertEqual(observations, [(True, 1)])
        self.assertEqual(
            len([event for event in self.events if event[0] == "error"]), len(rejected)
        )
        record = self.controller._records.get(attempt_id)
        self.assertEqual(record["count"], 1)
        self.assertEqual(record["end_reason"], "early_stop")
        self.assertEqual(len(self.controller._records.list_attempts()), 1)

    def test_errors_hide_credentials_before_they_reach_ui_events(self) -> None:
        self.controller._error(
            OSError("连接失败：rtsp://admin:p%40ss@192.168.1.20/live?token=secret")
        )
        text = [value for kind, value in self.events if kind == "error"][-1]
        self.assertNotIn("admin", text)
        self.assertNotIn("p%40ss", text)
        self.assertNotIn("secret", text)
        self.assertIn("192.168.1.20", text)

    def test_model_failure_closes_worker_but_clock_still_finishes_at_deadline(self) -> None:
        attempt_id = self._prepare()
        self._start_situp()
        self._situp_rep()
        worker = self.controller._worker
        worker.results.append(self._result(error=RuntimeError("识别进程异常")))
        self.controller._tick()
        record = self.controller._records.get(attempt_id)
        self.assertEqual(record["count"], 1)
        self.assertIsNone(record["finished_at"])
        self.assertTrue(self.controller._active)
        self.assertTrue(worker.closed)
        self.assertIsNone(self.controller._worker)
        self.clock.now = self.controller._session.deadline
        self.controller._tick()
        record = self.controller._records.get(attempt_id)
        self.assertEqual(record["count"], 1)
        self.assertEqual(record["end_reason"], "completed")
        self.assertEqual(record["elapsed"], 1)
        self.assertIn("识别进程异常", "；".join(record["review_reasons"]))

    def test_manual_stop_during_stream_failure_saves_at_click_time(self) -> None:
        attempt_id = self._prepare()
        self._start_situp()
        self._situp_rep()
        self.controller._feed.error = "模拟断流"
        self.controller._worker.pending = True
        elapsed = self.controller._session_values()["elapsed"]
        self.controller._dispatch("stop", {})
        self.controller._tick()
        self.assertTrue(self.controller._active)
        self.clock.now += 0.8
        self.controller._tick()
        record = self.controller._records.get(attempt_id)
        self.assertEqual(record["end_reason"], "early_stop")
        self.assertAlmostEqual(record["elapsed"], elapsed)
        self.assertEqual(record["count"], 1)

    def test_missing_feed_and_worker_cannot_hold_round_open_past_deadline(self) -> None:
        attempt_id = self._prepare()
        self._start_situp()
        self.controller._close_worker()
        self.controller._feed = None
        self.clock.now = self.controller._session.deadline
        self.controller._tick()
        record = self.controller._records.get(attempt_id)
        self.assertEqual(record["end_reason"], "completed")
        self.assertEqual(record["elapsed"], 1)
        self.assertTrue(self.recorders[-1].finished)

    def test_background_errors_in_real_thread_do_not_stop_clock_or_change_finished_phase(self):
        attempt_id = self._prepare()
        self._start_situp()
        self._situp_rep()
        deadline = self.controller._session.deadline
        observations = []

        def fail_devices(now):
            observations.append((self.controller._active, self.controller._phase))
            if len(observations) == 1:
                self.clock.now += 0.1
            elif len(observations) == 2:
                self.clock.now = deadline
            elif len(observations) == 3:
                self.controller._dispatch("shutdown", {})
                return
            raise OSError("模拟后台绘制或录像异常")

        with (
            patch.object(self.controller, "_initialize"),
            patch.object(self.controller, "_tick_devices", side_effect=fail_devices),
        ):
            self.controller._thread.start()
            self.controller._thread.join(timeout=3)
        self.assertFalse(self.controller._thread.is_alive())
        self.assertEqual(observations, [(True, "running")] * 2 + [(False, "finished")])
        record = self.controller._records.get(attempt_id)
        self.assertEqual(record["count"], 1)
        self.assertEqual(record["elapsed"], 1)
        self.assertEqual(record["end_reason"], "completed")
        self.assertIn("后台处理异常", record["review_reasons"])

    def test_pending_inference_timeout_keeps_full_elapsed_and_marks_review(self) -> None:
        attempt_id = self._prepare()
        self._start_situp()
        self._situp_rep()
        deadline = self.controller._session.deadline
        self.controller._worker.pending = True
        self.clock.now = deadline
        self.controller._tick()
        self.assertTrue(self.controller._active)
        self.assertEqual(self.controller._session_values()["remaining"], 0)
        self.clock.now += 0.8
        self.controller._tick()
        record = self.controller._records.get(attempt_id)
        self.assertEqual(record["end_reason"], "completed")
        self.assertEqual(record["elapsed"], 1)
        self.assertEqual(record["count"], 1)
        self.assertIn("结束时仍有待识别画面，请复核录像", record["review_reasons"])

    def test_next_is_available_during_result_speech_but_shutdown_waits(self) -> None:
        self._prepare(speech=True)
        worker, feed = self.controller._worker, self.controller._feed
        self._stop_and_drain()
        speaker = self.speakers[-1]
        self.assertTrue(any("未开始" in text for text in speaker.spoken))
        self.assertTrue(self.controller._can_next())
        self.controller._dispatch("next", {})
        self.assertTrue(speaker.busy)
        self.controller._dispatch("shutdown", {})
        self.controller._tick()
        self.assertFalse(self.controller._closed)
        speaker.busy = False
        self.controller._tick()
        self.assertTrue(self.controller._closed)
        self.controller._dispose()
        self.assertTrue(worker.closed)
        self.assertTrue(feed.closed)
        self.assertTrue(speaker.closed)
        self.assertTrue(self.recorders[-1].finished)

    def test_shutdown_is_blocked_if_database_cannot_save(self) -> None:
        self._prepare()
        self.controller._records.fail_finish = True
        self.controller._dispatch("shutdown", {})
        self.controller._tick()
        self.assertFalse(self.controller._closed)
        self.assertFalse(self.controller._closing)
        self.assertEqual(self.controller._record_status, "failed")
