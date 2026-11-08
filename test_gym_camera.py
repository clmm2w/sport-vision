"""Run a gym station against deterministic camera, GUI and storage boundaries."""

from contextlib import ExitStack, nullcontext
from dataclasses import dataclass
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from gym_calibration import Calibration
from gym_records import StationRecords
from gym_station import GymAttempt, run_station
from pose_worker import InferenceCancelled, PoseWorkerError
from situp_region import CameraRegion
from test_gym_station import pose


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

    def wait(self):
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
        self.raw = np.zeros((200, 300, 3), dtype=np.uint8)
        self.frames = [(step.captured_at, self.raw.copy()) if step.captured_at is not None else None
                       for step in steps]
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

    def run(self, install_model_boundary, *, automatic=True, silent=True,
            selected=None, finish_error=None, start_error=None):
        folder = self.case.enterContext(TemporaryDirectory())
        records = self.case.enterContext(StationRecords(Path(folder) / "attempts.sqlite3", "mat-test"))
        calibration = Calibration(0, (300, 200), (125, 120, 175, 160), (65, 45, 235, 170), None)
        with ExitStack() as stack:
            stack.enter_context(patch("gym_station.CameraFeed", return_value=nullcontext(self)))
            stack.enter_context(patch("gym_station.GymAttempt", side_effect=self.make_attempt))
            stack.enter_context(patch("gym_station.TEST_SECONDS", 1))
            stack.enter_context(patch("gym_station.monotonic", side_effect=lambda: self.now))
            stack.enter_context(patch("gym_station.Calibration.check", side_effect=self.check_calibration))
            stack.enter_context(patch("gym_station.CameraSpeech", return_value=self.speech))
            selected_mock = stack.enter_context(patch("gym_station.CameraRegion.select", return_value=selected))
            stack.enter_context(patch("gym_station.AttemptVideo", return_value=MagicMock(error="", last_saved_path=None)))
            stack.enter_context(patch("gym_station.open_preview"))
            stack.enter_context(patch("gym_station.draw_overlay", side_effect=lambda frame, landmarks, lines: self.overlays.append(list(lines))))
            stack.enter_context(patch("gym_station.cv2.imshow"))
            stack.enter_context(patch("gym_station.cv2.waitKey", side_effect=self.wait_key))
            stack.enter_context(patch("gym_station.cv2.getWindowProperty", return_value=1))
            stack.enter_context(patch("builtins.print"))
            starts = stack.enter_context(patch.object(records, "start", wraps=records.start))
            if start_error is not None:
                starts.side_effect = start_error
            if finish_error is not None:
                stack.enter_context(patch.object(records, "finish", side_effect=finish_error))
            install_model_boundary(stack, self)
            run_station("mat-test", None if automatic else calibration, records,
                        Path("unused-model.task"), silent, auto_camera=0 if automatic else None)
            return SimpleNamespace(scenario=self, records=records, starts=starts,
                                   selector=selected_mock, attempts=self.attempts,
                                   detections=self.detections, marker_checks=self.marker_checks,
                                   overlays=self.overlays, events=self.events)


def ready_steps(*, include_count=True):
    steps = [Step(10, 10, key=ord(" "))]
    # waitKey returns at the next scenario time; Space therefore requests
    # preparation at 10.1 and the five-second preparation ends at 15.1.
    steps.extend(Step(10 + tenth / 10, 10 + tenth / 10) for tenth in range(1, 52))
    if include_count:
        steps.extend((Step(15.2, 15.2, poses=[pose(up=True)]),
                      Step(15.3, 15.3, poses=[pose(up=True)])))
    return steps


def install_worker(stack, scenario):
    stack.enter_context(patch("gym_station.PoseWorker", return_value=nullcontext(
        SimpleNamespace(infer=scenario.infer))))


class GymCameraLoopTests(unittest.TestCase):
    def run_steps(self, steps, **kwargs):
        return StationScenario(self, steps).run(install_worker, **kwargs)

    @staticmethod
    def rows(run):
        with sqlite3.connect(run.records.path) as connection:
            return connection.execute("SELECT count, status FROM attempts ORDER BY attempt_id").fetchall()

    def test_deadline_frame_skips_marker_check_and_pose_model(self):
        steps = ready_steps()
        steps.extend(Step(15 + tenth / 10, 15 + tenth / 10) for tenth in range(4, 11))
        deadline_index = len(steps)
        steps.append(Step(16.1, 16.1, key=ord("q"), marker_issue="Camera moved",
                          inference_error=AssertionError("Model must not run after the deadline")))
        run = self.run_steps(steps)
        self.assertNotIn(deadline_index, run.marker_checks)
        self.assertNotIn(deadline_index, run.detections)
        self.assertEqual(self.rows(run), [(1, "completed")])
        self.assertEqual(run.attempts[-1].reason, "")

    def test_standby_region_selection_is_applied_and_running_r_is_ignored(self):
        selected = CameraRegion((300, 200), (60, 60, 230, 180), (125, 120, 175, 160))
        outside = pose(shift=150)
        steps = [Step(10, 10, key=ord("r")), Step(10.1, 10.1, key=ord(" "))]
        steps.extend(Step(10.1 + tenth / 10, 10.1 + tenth / 10,
                          key=ord("r") if tenth == 10 else -1,
                          poses=[pose(), outside]) for tenth in range(1, 52))
        steps.extend((Step(15.3, 15.3, key=ord("r"), poses=[pose(up=True), outside]),
                      Step(15.4, 15.4, poses=[outside, pose(up=True)]),
                      Step(15.5, 15.5, key=ord("q")), Step(15.6, 15.6, key=ord("q"))))
        run = self.run_steps(steps, selected=selected)
        run.selector.assert_called_once()
        self.assertEqual(len(run.attempts), 2)
        self.assertEqual(run.attempts[-1].tracker.motion_zone, selected.motion_zone)
        self.assertEqual(run.attempts[-1].tracker.hip_zone, selected.hip_zone)
        self.assertEqual(self.rows(run), [(1, "early_stop")])

    def test_result_page_region_selection_creates_a_fresh_standby_attempt(self):
        selected = CameraRegion((300, 200), (20, 60, 240, 180), (120, 120, 180, 160))
        run = self.run_steps(ready_steps() + [
            Step(15.4, 15.4, key=ord("q")),
            Step(15.5, 15.5, key=ord("r")),
            Step(15.6, 15.6, key=ord("q")),
        ], selected=selected)
        run.selector.assert_called_once()
        self.assertEqual(self.rows(run), [(1, "early_stop")])
        self.assertEqual(len(run.attempts), 2)
        fresh = run.attempts[-1]
        self.assertEqual(fresh.tracker.motion_zone, selected.motion_zone)
        self.assertIsNone(fresh.started_at)
        self.assertIsNone(fresh.attempt_id)

    def test_storage_error_locks_result_even_after_expiry_or_restart_keys(self):
        selected = CameraRegion((300, 200), (20, 60, 240, 180), (120, 120, 180, 160))
        run = self.run_steps(ready_steps() + [
            Step(15.4, 15.4, key=ord("q")),
            Step(30, 30, key=ord(" ")),
            Step(30.1, 30.1, key=ord("r")),
            Step(30.2, 30.2, key=ord("q")),
        ], selected=selected, finish_error=sqlite3.OperationalError("Disk full"))
        self.assertEqual(run.starts.call_count, 1)
        self.assertEqual(len(run.attempts), 1)
        run.selector.assert_not_called()
        self.assertEqual((run.attempts[-1].status, run.attempts[-1].count), ("storage_error", 1))
        self.assertTrue(any("Result NOT saved" in lines for lines in run.overlays))

    def test_result_exit_waits_for_final_speech_before_context_closes(self):
        run = self.run_steps(ready_steps() + [
            Step(15.4, 15.4, key=ord("q")), Step(15.5, 15.5, key=ord("q")),
        ], silent=False)
        finishes = [index for index, event in enumerate(run.events)
                    if event[0] == "speech_play" and event[1].startswith("停止")]
        self.assertEqual(len(finishes), 1)
        self.assertIn("已确认1次", run.events[finishes[0]][1])
        wait_index = run.events.index(("speech_wait", None))
        exit_index = run.events.index(("speech_exit", None))
        self.assertLess(finishes[0], wait_index)
        self.assertLess(wait_index, exit_index)

    def test_cancelled_inference_preserves_score_and_never_infers_next_frame(self):
        steps = ready_steps() + [
            Step(15.4, 15.4, key=ord("q"), inference_error=InferenceCancelled(ord("q"))),
            Step(15.5, 15.5, key=ord("q"),
                 inference_error=AssertionError("No inference after operator cancellation")),
        ]
        run = self.run_steps(steps)
        self.assertEqual(self.rows(run), [(1, "early_stop")])
        self.assertEqual(run.attempts[-1].count, 1)
        self.assertIn(len(steps) - 2, run.detections)
        self.assertNotIn(len(steps) - 1, run.detections)

    def test_model_timeout_keeps_confirmed_score_and_records_interruption(self):
        run = self.run_steps(ready_steps() + [
            Step(15.4, 15.4, inference_error=PoseWorkerError("Pose inference timed out")),
            Step(15.5, 15.5, key=ord("q")),
        ])
        self.assertEqual(self.rows(run), [(1, "equipment_interrupted")])
        self.assertIn("Pose inference timed out", run.attempts[-1].reason)
        self.assertEqual(run.attempts[-1].count, 1)

    def test_cancelled_inference_during_preparation_never_creates_a_zero_score(self):
        run = self.run_steps([
            Step(10, 10, key=ord(" ")),
            Step(10.1, 10.1, key=ord("q"), inference_error=InferenceCancelled(ord("q"))),
            Step(10.2, 10.2, key=ord("q")),
        ])
        self.assertEqual(self.rows(run), [])
        run.starts.assert_not_called()
        self.assertIsNone(run.attempts[-1].started_at)
        self.assertEqual(run.attempts[-1].status, "early_stop")
        self.assertTrue(any("No score - test did not start" in lines for lines in run.overlays))

    def test_model_timeout_during_preparation_never_creates_a_zero_score(self):
        run = self.run_steps([
            Step(10, 10, key=ord(" ")),
            Step(10.1, 10.1, inference_error=PoseWorkerError("Pose initialization timed out")),
            Step(10.2, 10.2, key=ord("q")),
        ])
        self.assertEqual(self.rows(run), [])
        run.starts.assert_not_called()
        self.assertIsNone(run.attempts[-1].started_at)
        self.assertEqual(run.attempts[-1].status, "equipment_interrupted")
        self.assertTrue(any("No score - test did not start" in lines for lines in run.overlays))


if __name__ == "__main__":
    unittest.main()
