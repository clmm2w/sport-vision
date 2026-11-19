"""Run a gym station against deterministic camera, GUI and storage boundaries."""

from contextlib import ExitStack, nullcontext
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from sport_vision.vision.gym_calibration import Calibration
from sport_vision.storage.gym_records import StationRecords
from sport_vision.cli.gym_station import GymAttempt, run_station
from sport_vision.vision.pose_worker import InferenceCancelled, PoseResult
from tests.helpers.gym import pose


@dataclass
class Step:
    now: float
    captured_at: float | None = None
    key: int = -1
    poses: list | None = None
    camera_error: str = ""
    marker_issue: str = ""
    inference_error: Exception | None = None


class Speech:
    def __init__(self, events):
        self.events = events
        self.busy = False

    def __enter__(self):
        self.events.append(("speech_enter", None))
        return self

    def __exit__(self, *exc):
        self.events.append(("speech_exit", None))

    def play(self, text):
        self.events.append(("speech_play", text))

    def wait(self, timeout=30):
        self.events.append(("speech_wait", None))


class StationScenario:
    """One GUI iteration per step, with stable frame identity within a step.

    Model boundary installation is supplied by the caller so the clock, GUI,
    camera, scoring and persistence harness is independent of worker transport.
    """

    def __init__(self, case, steps):
        self.case = case
        self.steps = steps
        self.index = 0
        self.now = steps[0].now
        self.events = []
        self.overlays = []
        self.attempts = []
        self.detections = []
        self.marker_checks = []
        self.shown = []
        self.overlay_landmarks = []
        self.raw = np.zeros((200, 300, 3), dtype=np.uint8)
        self.frames = [
            (step.captured_at, self.raw.copy()) if step.captured_at is not None else None
            for step in steps
        ]
        self.speech = Speech(self.events)

    @property
    def current(self):
        if self.index >= len(self.steps):
            self.case.fail("The station did not exit within the supplied GUI scenario")
        return self.steps[self.index]

    @property
    def latest(self):
        self.current
        return self.frames[self.index]

    @property
    def error(self):
        return self.current.camera_error

    def wait_key(self, *args):
        key = self.current.key
        self.index += 1
        if self.index < len(self.steps):
            self.now = self.steps[self.index].now
        return key

    def make_attempt(self, *args, **kwargs):
        attempt = GymAttempt(*args, **kwargs)
        self.attempts.append(attempt)
        return attempt

    def check_calibration(self, frame):
        self.marker_checks.append(self.index)
        return self.current.marker_issue or None

    def infer(self, *args, **kwargs):
        self.detections.append(self.index)
        error = self.current.inference_error
        if error is not None:
            if isinstance(error, InferenceCancelled):
                # Model polling consumed the operator's GUI event, so the
                # outer loop receives it via pending_keys instead of waitKey.
                self.wait_key()
            raise error
        return self.current.poses if self.current.poses is not None else [pose()]

    def run(
        self,
        install_model_boundary,
        *,
        automatic=True,
        silent=True,
        selected=None,
        finish_error=None,
        start_error=None,
        record=False,
        recording_writer=None,
    ):
        folder = self.case.enterContext(TemporaryDirectory())
        records = self.case.enterContext(
            StationRecords(Path(folder) / "attempts.sqlite3", "mat-test")
        )
        calibration = Calibration(0, (300, 200), (125, 120, 175, 160), (65, 45, 235, 170), None)
        with ExitStack() as stack:
            stack.enter_context(
                patch("sport_vision.cli.gym_station.CameraFeed", return_value=nullcontext(self))
            )
            stack.enter_context(
                patch("sport_vision.cli.gym_station.GymAttempt", side_effect=self.make_attempt)
            )
            stack.enter_context(patch("sport_vision.cli.gym_station.TEST_SECONDS", 1))
            stack.enter_context(
                patch("sport_vision.cli.gym_station.monotonic", side_effect=lambda: self.now)
            )
            stack.enter_context(
                patch(
                    "sport_vision.cli.gym_station.Calibration.check",
                    side_effect=self.check_calibration,
                )
            )
            stack.enter_context(
                patch("sport_vision.cli.gym_station.CameraSpeech", return_value=self.speech)
            )
            selected_mock = stack.enter_context(
                patch("sport_vision.cli.gym_station.CameraRegion.select", return_value=selected)
            )
            recording = recording_writer or MagicMock(error="", last_saved_path=None)
            stack.enter_context(
                patch("sport_vision.cli.gym_station.AttemptVideo", return_value=recording)
            )
            stack.enter_context(patch("sport_vision.cli.gym_station.open_preview"))

            def draw(frame, landmarks, lines):
                self.overlays.append(list(lines))
                self.overlay_landmarks.append(landmarks)

            stack.enter_context(
                patch("sport_vision.cli.gym_station.draw_overlay", side_effect=draw)
            )
            stack.enter_context(
                patch(
                    "sport_vision.cli.gym_station.cv2.imshow",
                    side_effect=lambda window, frame: self.shown.append(frame.copy()),
                )
            )
            stack.enter_context(
                patch("sport_vision.cli.gym_station.cv2.waitKey", side_effect=self.wait_key)
            )
            stack.enter_context(
                patch("sport_vision.cli.gym_station.cv2.getWindowProperty", return_value=1)
            )
            stack.enter_context(patch("builtins.print"))
            starts = stack.enter_context(patch.object(records, "start", wraps=records.start))
            if start_error is not None:
                starts.side_effect = start_error
            if finish_error is not None:
                stack.enter_context(patch.object(records, "finish", side_effect=finish_error))
            install_model_boundary(stack, self)
            run_station(
                "mat-test",
                None if automatic else calibration,
                records,
                Path("unused-model.task"),
                silent,
                record=record,
                auto_camera=0 if automatic else None,
            )
            return SimpleNamespace(
                scenario=self,
                records=records,
                starts=starts,
                selector=selected_mock,
                attempts=self.attempts,
                detections=self.detections,
                marker_checks=self.marker_checks,
                overlays=self.overlays,
                events=self.events,
                recording=recording,
            )


def ready_steps(*, include_count=True):
    steps = [Step(10, 10, key=ord(" "))]
    # waitKey returns at the next scenario time; Space therefore requests
    # preparation at 10.1 and the five-second preparation ends at 15.1.
    steps.extend(Step(10 + tenth / 10, 10 + tenth / 10) for tenth in range(1, 52))
    if include_count:
        steps.extend(
            (Step(15.2, 15.2, poses=[pose(up=True)]), Step(15.3, 15.3, poses=[pose(up=True)]))
        )
    return steps


def install_worker(stack, scenario):
    stack.enter_context(
        patch(
            "sport_vision.cli.gym_station.PoseWorker",
            return_value=nullcontext(SimpleNamespace(infer=scenario.infer)),
        )
    )


class DeferredWorker:
    """Deterministic asynchronous boundary: GUI steps advance model delivery."""

    def __init__(self, scenario, delays=None):
        self.scenario = scenario
        self.delays = delays or {}
        self.generation = 0
        self.requests = []
        self.submitted = []
        self.delivered = []
        self.flushes = 0

    @property
    def stats(self):
        return {"generation": self.generation}

    def submit(self, frame, timestamp_ms, metadata=None):
        state = self.scenario
        self.submitted.append(state.index)
        result = PoseResult(
            len(self.submitted),
            self.generation,
            frame,
            timestamp_ms,
            metadata,
            state.current.poses if state.current.poses is not None else [pose()],
            state.current.inference_error,
            state.now,
            state.now,
            state.now,
        )
        self.requests.append((state.index + self.delays.get(state.index, 1), result))
        return result.request_id

    def take_result(self):
        if not self.requests or self.requests[0][0] > self.scenario.index:
            return None
        _, result = self.requests.pop(0)
        self.delivered.append(result)
        return result

    def pending_before(self, timestamp_ms):
        return any(result.timestamp_ms <= timestamp_ms for _, result in self.requests)

    def flush(self):
        self.generation += 1
        self.flushes += 1
        self.requests.clear()
