"""Exercise the live camera loop without a physical camera, GUI or speech."""

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from situp_demo import process_camera
from pose_worker import InferenceCancelled, PoseWorkerError
from situp_camera import CameraAttempt
from situp_counter import Landmark
from test_situp_counter import pose


def step(now, *, captured_at=None, up=False, key=-1, fault="", processed_at=None, poses=None, pose_error=None):
    return SimpleNamespace(now=now, captured_at=captured_at, up=up, key=key,
                           fault=fault, processed_at=processed_at, poses=poses, pose_error=pose_error)


class CameraLoopTests(unittest.TestCase):
    def run_camera(self, steps, *, silent=True, record=False):
        scenario = SimpleNamespace(index=0, now=steps[0].now)
        sessions = []
        detections = []
        overlays = []
        raw = np.zeros((200, 300, 3), dtype=np.uint8)

        class Feed:
            @property
            def latest(self):
                captured_at = steps[scenario.index].captured_at
                return (captured_at, raw) if captured_at is not None else None

            @property
            def error(self):
                return steps[scenario.index].fault

        def make_session(hip_zone, motion_zone):
            session = CameraAttempt(hip_zone, motion_zone, prep_seconds=0, test_seconds=1)
            sessions.append(session)
            return session

        def detect(*args, **kwargs):
            current = steps[scenario.index]
            detections.append(scenario.index)
            if current.pose_error is not None:
                raise current.pose_error
            if current.processed_at is not None:
                scenario.now = current.processed_at
            return current.poses if current.poses is not None else [pose(up=current.up)]

        def wait_key(*args):
            key = steps[scenario.index].key
            scenario.index += 1
            if scenario.index < len(steps):
                scenario.now = steps[scenario.index].now
            elif key not in (27, ord("q")):
                self.fail("Camera loop did not exit after the supplied scenario")
            return key

        speech = MagicMock()
        printer = MagicMock()
        with (
            patch("situp_demo.CameraFeed", return_value=nullcontext(Feed())),
            patch("situp_demo.PoseWorker", return_value=nullcontext(SimpleNamespace(infer=detect))),
            patch("situp_demo.CameraAttempt", side_effect=make_session),
            patch("gym_tracking.READY_SECONDS", 0),
            patch("situp_demo.CameraSpeech", return_value=nullcontext(speech)) as speech_factory,
            patch("situp_demo.monotonic", side_effect=lambda: scenario.now),
            patch("situp_demo.detect_poses", side_effect=detect),
            patch("situp_demo.AttemptVideo") as recording,
            patch("situp_demo.open_preview"),
            patch("situp_demo.draw_overlay", side_effect=lambda frame, landmarks, lines: overlays.append(list(lines))),
            patch("situp_demo.cv2.imshow"),
            patch("situp_demo.cv2.waitKey", side_effect=wait_key),
            patch("situp_demo.cv2.getWindowProperty", return_value=1),
            patch("situp_demo.cv2.destroyAllWindows"),
            patch("builtins.print", printer),
        ):
            process_camera(0, Path("fake-model.task"), silent=silent, record=record)
        return SimpleNamespace(session=sessions[-1], detections=detections, overlays=overlays,
                               speech=speech, speech_factory=speech_factory, printer=printer,
                               recording=recording.return_value)

    @staticmethod
    def first_rep():
        return [
            step(10, captured_at=10, key=ord(" ")),
            step(10.1, captured_at=10.1),
            step(10.2, captured_at=10.2),
            step(10.3, captured_at=10.3, up=True),
            step(10.4, captured_at=10.4, up=True),
        ]

    def test_disconnection_preserves_confirmed_count_and_shows_result(self):
        run = self.run_camera(self.first_rep() + [
            step(10.5, fault="Camera disconnected"),
            step(10.6, fault="Camera disconnected", key=ord("q")),
        ], silent=False)
        result = run.session.snapshot(10.6)
        self.assertEqual((result.phase, result.result.count, result.end_reason),
                         ("finished", 1, "equipment_interrupted"))
        self.assertIn("Camera disconnected", result.review_reasons)
        self.assertEqual(run.detections, [0, 1, 2, 3, 4])
        self.assertTrue(any("Confirmed score: 1 sit-ups" in lines for lines in run.overlays))
        spoken = [call.args[0] for call in run.speech.play.call_args_list]
        self.assertEqual(sum("本次已确认1个" in cue for cue in spoken), 1)
        self.assertTrue(any("设备中断" in cue for cue in spoken))

    def test_q_finishes_before_processing_any_further_camera_frame(self):
        run = self.run_camera(self.first_rep() + [
            step(10.5, captured_at=10.5, up=True, key=ord("q")),
            step(10.6, captured_at=10.6, key=ord("q")),
        ])
        result = run.session.snapshot(10.6)
        self.assertEqual((result.result.count, result.end_reason), (1, "early_stop"))
        self.assertEqual(run.detections, [0, 1, 2, 3, 4, 5])
        self.assertTrue(any("Confirmed score: 1 sit-ups" in lines for lines in run.overlays))

    def test_same_captured_frame_is_not_inferred_or_recorded_twice(self):
        run = self.run_camera([
            step(10, captured_at=10, key=ord(" ")),
            step(10.1, captured_at=10.1),
            step(10.2, captured_at=10.1),
            step(10.3, captured_at=10.1, key=ord("q")),
            step(10.4, captured_at=10.4, key=ord("q")),
        ], record=True)
        self.assertEqual(run.detections, [0, 1])
        self.assertEqual(run.recording.write.call_count, 1)

    def test_bystander_order_does_not_select_the_wrong_person(self):
        outside = [Landmark(point.x + 300, point.y, point.visibility) for point in pose(up=True)]
        run = self.run_camera([
            step(10, captured_at=10, key=ord(" "), poses=[outside, pose()]),
            step(10.1, captured_at=10.1, poses=[pose(), outside]),
            step(10.2, captured_at=10.2, poses=[outside, pose(up=True)]),
            step(10.3, captured_at=10.3, poses=[pose(up=True), outside], key=ord("q")),
            step(10.4, key=ord("q")),
        ])
        result = run.session.snapshot(10.4)
        self.assertEqual(result.result.count, 1)
        self.assertEqual(result.review_reasons, ())
        self.assertEqual(result.end_reason, "early_stop")

    def test_bystander_entering_area_ends_test_before_adding_rep(self):
        intruder = [Landmark(point.x + 30, point.y, point.visibility) for point in pose(up=True)]
        run = self.run_camera([
            step(10, captured_at=10, key=ord(" ")),
            step(10.1, captured_at=10.1),
            step(10.2, captured_at=10.2, up=True),
            step(10.3, captured_at=10.3, poses=[pose(up=True), intruder]),
            step(10.4, key=ord("q")),
        ], record=True)
        result = run.session.snapshot(10.4)
        self.assertEqual(result.result.count, 0)
        self.assertEqual(result.end_reason, "retake_required")
        self.assertTrue(any("Retake required" in lines for lines in run.overlays))
        self.assertEqual(run.recording.write.call_count, 3)
        self.assertAlmostEqual(run.recording.write.call_args.args[1], 10.3)

    def test_cannot_change_region_during_running_attempt(self):
        with patch("situp_demo.CameraRegion.select") as select:
            self.run_camera([
                step(10, captured_at=10, key=ord(" ")),
                step(10.1, captured_at=10.1, key=ord("r")),
                step(10.2, captured_at=10.2, key=ord("q")),
                step(10.3, key=ord("q")),
            ])
        select.assert_not_called()

    def test_selecting_area_in_standby_applies_to_next_attempt(self):
        from situp_region import CameraRegion
        selected = CameraRegion((300, 200), (20, 70, 220, 180), (90, 130, 130, 170))
        with patch("situp_demo.CameraRegion.select", return_value=selected) as select:
            run = self.run_camera([
                step(10, captured_at=10, key=ord("r")),
                step(10.1, captured_at=10.1, key=ord(" ")),
                step(10.2, captured_at=10.2),
                step(10.3, captured_at=10.3, up=True),
                step(10.4, captured_at=10.4, up=True, key=ord("q")),
                step(10.5, key=ord("q")),
            ])
        select.assert_called_once()
        self.assertEqual(run.session.tracker.motion_zone, selected.motion_zone)
        self.assertEqual(run.session.snapshot(10.5).result.count, 1)

    def test_silent_does_not_initialize_speech(self):
        run = self.run_camera([
            step(10, captured_at=10, key=ord(" ")),
            step(10.1, captured_at=10.1, key=ord("q")),
            step(10.2, key=ord("q")),
        ])
        run.speech_factory.assert_not_called()

    def test_model_timeout_preserves_score_and_waits_for_final_speech(self):
        run = self.run_camera(self.first_rep() + [
            step(10.5, captured_at=10.5, pose_error=PoseWorkerError("Pose inference timed out")),
            step(10.6, key=ord("q")),
        ], silent=False)
        result = run.session.snapshot(10.6)
        self.assertEqual((result.result.count, result.end_reason), (1, "equipment_interrupted"))
        self.assertIn("Pose inference timed out", result.review_reasons)
        run.speech.wait.assert_called_once()

    def test_model_cancel_keeps_score_and_does_not_process_a_new_frame(self):
        run = self.run_camera(self.first_rep() + [
            step(10.5, captured_at=10.5, pose_error=InferenceCancelled(ord("q"))),
            step(10.6, captured_at=10.6, key=ord("q")),
        ])
        result = run.session.snapshot(10.6)
        self.assertEqual((result.result.count, result.end_reason), (1, "early_stop"))
        self.assertEqual(run.detections, [0, 1, 2, 3, 4, 5])

    def test_model_timeout_before_ready_has_no_score(self):
        run = self.run_camera([
            step(10, captured_at=10, key=ord(" ")),
            step(10.1, captured_at=10.1, pose_error=PoseWorkerError("Pose initialization timed out")),
            step(10.2, key=ord("q")),
        ])
        result = run.session.snapshot(10.2)
        self.assertFalse(result.test_started)
        self.assertEqual(result.end_reason, "equipment_interrupted")
        self.assertTrue(any("No score - test did not start" in lines for lines in run.overlays))

    def test_postdeadline_capture_skips_slow_model_and_completes(self):
        run = self.run_camera([
            step(10, captured_at=10, key=ord(" ")),
            step(10.1, captured_at=10.1),
            step(10.2, captured_at=10.2),
            step(10.4, captured_at=10.4),
            step(10.6, captured_at=10.6),
            step(10.8, captured_at=10.8),
            step(11, captured_at=11),
            step(11.2, captured_at=11.2, processed_at=20, key=ord("q")),
        ])
        result = run.session.snapshot(11.2)
        self.assertNotIn(7, run.detections)
        self.assertEqual(result.end_reason, "completed")
        self.assertEqual(result.review_reasons, ())

    def test_predeadline_capture_is_accepted_after_wall_clock_deadline(self):
        for delivered_at in (10.95, 11.02):
            with self.subTest(delivered_at=delivered_at):
                run = self.run_camera([
                    step(10, captured_at=10, key=ord(" ")),
                    step(10.1, captured_at=10.1),
                    step(10.2, captured_at=10.2),
                    step(10.4, captured_at=10.4),
                    step(10.6, captured_at=10.6),
                    step(10.7, captured_at=10.7),
                    step(10.85, captured_at=10.85, up=True),
                    step(delivered_at, captured_at=10.95, processed_at=11.05, up=True),
                    step(11.1, captured_at=11.1, key=ord("q")),
                ])
                result = run.session.snapshot(11.1)
                self.assertEqual((result.result.count, result.end_reason), (1, "completed"))
                self.assertIn(7, run.detections)
                self.assertEqual(result.elapsed_seconds, 1)


if __name__ == "__main__":
    unittest.main()
