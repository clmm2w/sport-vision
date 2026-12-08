from contextlib import ExitStack, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import av
import cv2
import numpy as np

from sport_vision.application.jump_rope_live import LivePreviewState, run_live
from sport_vision.cli.jump_rope import main
from sport_vision.cli.jump_rope_preview import render
from sport_vision.common.paths import JUMP_ROPE_DIR
from sport_vision.exercises.situp_counter import Landmark


class _Clock:
    ms = 10_000

    def monotonic(self):
        return self.ms / 1000

    def step(self, _):
        self.ms += 20


_START_MS = 13_820
_AIRBORNE = range(40, 120, 20)


def _pose(timestamp):
    lift = 20 if timestamp - _START_MS in _AIRBORNE else 0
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
    return pose


class _Camera:
    error = ""
    fps = 50

    def __init__(self, clock):
        self.clock = clock
        self.plain = np.full((300, 320, 3), 135, dtype=np.uint8)
        self.images = {}
        for time, segment in (
            (40, ((207, 225), (196, 250))),
            (60, ((146, 253), (174, 253))),
            (80, ((113, 227), (123, 251))),
        ):
            frame = self.plain.copy()
            cv2.line(frame, *segment, (0, 225, 0), 2)
            self.images[time] = frame

    @property
    def latest(self):
        return self.clock.monotonic(), self.images.get(self.clock.ms - _START_MS, self.plain)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return None


class _Worker:
    pending = None

    def submit(self, _image, timestamp):
        # No pose result on the under-foot frame. It remains available to the rope branch.
        if timestamp != _START_MS + 60:
            self.pending = SimpleNamespace(
                timestamp_ms=timestamp, error=None, poses=[_pose(timestamp)]
            )

    def take_result(self):
        result, self.pending = self.pending, None
        return result

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return None


class _Recorder:
    error = ""
    last_saved_path = None
    dropped_frames = 0

    def __init__(self):
        self.times = []
        self.finished = False

    def set_fps(self, fps):
        self.fps = fps

    def write(self, _image, captured, _label):
        self.times.append(captured)

    def finish(self):
        self.finished = True


class LiveJumpRopeTests(unittest.TestCase):
    def _run(self, root, *, duration_ms, stop_at=None, recorder=None, preview=None):
        clock = _Clock()
        messages = []

        def step(delay):
            if stop_at is not None and clock.ms == stop_at:
                raise KeyboardInterrupt()
            clock.step(delay)

        model = root / "模型.task"
        model.touch()
        with ExitStack() as stack:
            for name, value in (
                ("CameraFeed", lambda _, **_kw: _Camera(clock)),
                ("QueuedPoseWorker", lambda *_args, **_kwargs: _Worker()),
                ("monotonic", clock.monotonic),
                ("sleep", step),
            ):
                stack.enter_context(patch(f"sport_vision.application.jump_rope_live.{name}", value))
            if recorder is not None:
                stack.enter_context(
                    patch(
                        "sport_vision.application.jump_rope_live.AsyncAttemptVideo",
                        return_value=recorder,
                    )
                )
            final = run_live(
                0,
                model,
                root,
                duration_ms=duration_ms,
                facing="right",
                rope_hue=60,
                notify=lambda message: messages.append((clock.ms, message)),
                preview=preview,
            )
        return final, messages

    def test_minute_timer_counts_before_deadline_and_records_each_capture(self):
        with TemporaryDirectory() as directory:
            recorder = _Recorder()
            final, messages = self._run(Path(directory), duration_ms=60_000, recorder=recorder)
            self.assertEqual(final.status, "completed")
            self.assertEqual(final.duration_ms, 60_000)
            self.assertEqual(final.result.count, 1)
            self.assertEqual(final.result.events[0].passage_ms, 60)
            times = {message: timestamp for timestamp, message in messages}
            self.assertEqual(times["开始。已确认 0 次。"], _START_MS)
            self.assertLess(times["已确认 1 次。"], _START_MS + 500)
            self.assertEqual(times["时间到，正在保存录像。"], _START_MS + 60_000)
            self.assertTrue(recorder.finished)
            self.assertEqual(len(recorder.times), 3000)
            self.assertEqual(recorder.times[0], _START_MS / 1000)
            self.assertLess(recorder.times[-1], (_START_MS + 60_000) / 1000)

    def test_ctrl_c_saves_the_started_round(self):
        with TemporaryDirectory() as directory:
            final, _ = self._run(Path(directory), duration_ms=60_000, stop_at=_START_MS + 500)
            self.assertEqual(final.status, "early_stop")
            self.assertEqual(final.duration_ms, 500)
            self.assertEqual(final.result.count, 1)
            self.assertTrue(final.video.is_file())
            self.assertEqual(final.recording_dropped_frames, 0)
            with av.open(str(final.video)) as clip:
                self.assertEqual(sum(1 for _ in clip.decode(video=0)), 26)

    def test_ctrl_c_before_start_creates_no_recording(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            final, _ = self._run(root, duration_ms=60_000, stop_at=11_000)
            self.assertIsNone(final)
            self.assertEqual(list(root.glob("*.mp4")), [])

    def test_cli_defaults_to_computer_camera_and_isolated_recording_directory(self):
        with (
            patch("sport_vision.cli.jump_rope.run_live", return_value=None) as run,
            redirect_stdout(StringIO()),
        ):
            self.assertEqual(main(["--facing", "right"]), 0)

        self.assertEqual(run.call_args.args[0], 0)
        self.assertEqual(run.call_args.args[2], JUMP_ROPE_DIR)
        self.assertEqual(run.call_args.kwargs["duration_ms"], 60_000)

    def test_preview_can_arm_before_standing_and_reports_running_count(self):
        phases = []

        def preview(_frame, state):
            phases.append(state.phase)
            if len(phases) == 1:
                return "start"
            return None

        with TemporaryDirectory() as directory:
            final, _ = self._run(
                Path(directory), duration_ms=400, recorder=_Recorder(), preview=preview
            )
        self.assertEqual(
            list(dict.fromkeys(phases)), ["waiting", "align", "prep", "running", "saving"]
        )
        self.assertEqual(final.result.count, 1)

    def test_scoreboard_draws_chinese_chrome_without_mutating_camera_frame(self):
        frame = np.full((108, 192, 3), 130, dtype=np.uint8)
        canvas = render(frame, LivePreviewState("running", 45_000, 12))
        self.assertTrue(np.all(frame == 130))
        self.assertTrue(np.all(canvas[120:200, 300:400] == 130))
        self.assertGreater(np.count_nonzero(canvas[605:635] > 160), 50)
