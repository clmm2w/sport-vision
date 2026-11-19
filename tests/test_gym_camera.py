"""Run a gym station against deterministic camera, GUI and storage boundaries."""

from contextlib import closing, nullcontext
import sqlite3
import unittest
from unittest.mock import MagicMock, patch


from sport_vision.camera.camera_frames import CameraFrame
from sport_vision.vision.pose_worker import InferenceCancelled, PoseWorkerError
from sport_vision.vision.situp_region import CameraRegion
from tests.helpers.gym import pose
from tests.helpers.gym_scenario import (
    Step,
    StationScenario,
    ready_steps,
    install_worker,
    DeferredWorker,
)


class QueuedGymCameraLoopTests(unittest.TestCase):
    def run_steps(
        self,
        steps,
        *,
        delays=None,
        automatic=True,
        network=False,
        reconnect_at=None,
        record=False,
        recording_writer=None,
    ):
        scenario = StationScenario(self, steps)
        if network:
            scenario.frames = [
                CameraFrame(
                    step.captured_at,
                    scenario.raw.copy(),
                    received_at=step.now,
                    stream_id=(
                        "source-2"
                        if reconnect_at is not None and index >= reconnect_at
                        else "source-1"
                    ),
                    sequence=index,
                    source_pts=index * 2,
                    time_base=(1, 100),
                )
                if step.captured_at is not None
                else None
                for index, step in enumerate(steps)
            ]
        worker = DeferredWorker(scenario, delays)

        def install(stack, state):
            stack.enter_context(
                patch("sport_vision.cli.gym_station.PoseWorker", return_value=nullcontext(worker))
            )

        return scenario.run(
            install, automatic=automatic, record=record, recording_writer=recording_writer
        ), worker

    def test_pending_predeadline_result_can_confirm_count_after_deadline(self):
        steps = ready_steps(include_count=False)
        steps.extend(Step(15 + tenth / 10, 15 + tenth / 10) for tenth in range(2, 9))
        steps.append(Step(15.9, 15.9, poses=[pose(up=True)]))
        last_valid = len(steps)
        steps.append(Step(16.0, 16.0, poses=[pose(up=True)]))
        cutoff = len(steps)
        steps.extend([Step(16.1, 16.1), Step(16.2, 16.2, key=ord("q"))])
        run, worker = self.run_steps(steps, delays={last_valid: 2}, network=True)
        self.assertEqual(GymCameraLoopTests.rows(run), [(1, "completed")])
        self.assertNotIn(cutoff, worker.submitted)
        self.assertNotIn(cutoff + 1, worker.submitted)
        self.assertNotIn(cutoff, run.marker_checks)
        self.assertEqual(worker.delivered[-1].metadata.source_pts, last_valid * 2)

    def test_preview_and_manual_stop_continue_while_inference_is_pending(self):
        steps = [
            Step(10, 10, key=ord(" ")),
            Step(10.1, 10.1),
            Step(10.2, 10.2),
            Step(10.3, 10.3, key=ord("q")),
            Step(10.4, 10.4, key=ord("q")),
        ]
        run, worker = self.run_steps(steps, delays={1: 100})
        self.assertEqual(run.attempts[-1].status, "early_stop")
        self.assertEqual(GymCameraLoopTests.rows(run), [])
        self.assertEqual(len(run.scenario.shown), len(steps))
        self.assertEqual(worker.delivered, [])
        self.assertNotIn(4, worker.submitted)
        self.assertTrue(all(landmarks is None for landmarks in run.scenario.overlay_landmarks))

    def test_old_result_landmarks_never_overlay_a_newer_preview(self):
        run, worker = self.run_steps(
            ready_steps() + [Step(15.4, 15.4, key=ord("q")), Step(15.5, 15.5, key=ord("q"))]
        )
        self.assertEqual(run.attempts[-1].count, 1)
        self.assertTrue(worker.delivered)
        self.assertTrue(all(landmarks is None for landmarks in run.scenario.overlay_landmarks))

    def test_watchdog_uses_receive_time_separately_from_source_time(self):
        steps = [
            Step(10, 1, key=ord(" ")),
            Step(10.1, 1.1),
            Step(10.2, 1.2, key=ord("q")),
            Step(10.3, 1.3, key=ord("q")),
        ]
        run, worker = self.run_steps(steps, network=True)
        self.assertEqual(run.attempts[-1].status, "early_stop")
        self.assertTrue(worker.delivered)
        self.assertNotIn("超时", run.attempts[-1].reason)

    def test_deadline_pending_work_has_bounded_grace(self):
        steps = ready_steps(include_count=False)
        steps.extend(Step(15 + tenth / 10, 15 + tenth / 10) for tenth in range(2, 10))
        pending = len(steps)
        steps.extend([Step(16.0, 16.0), Step(16.1, 16.1), Step(16.9, 16.9, key=ord("q"))])
        run, worker = self.run_steps(steps, delays={pending: 100}, network=True)
        self.assertEqual(run.attempts[-1].status, "equipment_interrupted")
        self.assertIn("截止时间前", run.attempts[-1].reason)
        self.assertEqual(GymCameraLoopTests.rows(run), [(0, "equipment_interrupted")])

    def test_reconnected_stream_discards_pending_pose_and_preserves_score(self):
        steps = ready_steps() + [Step(15.4, 15.4)]
        reconnect = len(steps)
        steps.extend([Step(15.5, 15.5), Step(15.6, 15.6, key=ord("q"))])
        run, worker = self.run_steps(steps, network=True, reconnect_at=reconnect)
        self.assertEqual(GymCameraLoopTests.rows(run), [(1, "equipment_interrupted")])
        self.assertIn("重新连接", run.attempts[-1].reason)
        self.assertNotIn(reconnect, worker.submitted)
        self.assertFalse(worker.requests)

    def test_async_id_input_keeps_q_as_student_character(self):
        keys = [ord("i"), ord("Q"), ord("0"), ord("0"), ord("1"), 13, 27]
        steps = [Step(10 + index / 10, 10 + index / 10, key=key) for index, key in enumerate(keys)]
        run, worker = self.run_steps(steps, automatic=False, delays={0: 100})
        self.assertEqual(run.attempts[-1].student, "Q001")
        self.assertEqual(run.scenario.index, len(keys))
        self.assertEqual(GymCameraLoopTests.rows(run), [])

    def test_raw_timeline_uses_the_scored_frame_source_timestamp(self):
        writer = MagicMock(raw_stream=True, error="", last_saved_path=None)
        run, worker = self.run_steps(
            ready_steps() + [Step(15.4, 15.4, key=ord("q")), Step(15.5, 15.5, key=ord("q"))],
            network=True,
            record=True,
            recording_writer=writer,
        )
        scored = [
            call for call in writer.note.call_args_list if call.kwargs.get("frame") is not None
        ]
        self.assertTrue(scored)
        for call in scored:
            self.assertEqual(call.args[0], call.kwargs["frame"][0])
            self.assertIsNotNone(call.kwargs["frame"].source_pts)
        self.assertEqual(scored[-1].kwargs["count"], 1)
        self.assertAlmostEqual(scored[-1].kwargs["frame"][0], 15.3)
        final = [call for call in writer.note.call_args_list if call.kwargs.get("final")]
        self.assertTrue(final)
        self.assertNotIn("frame", final[-1].kwargs)

    def test_usb_recording_keeps_new_frames_while_pose_is_pending(self):
        writer = MagicMock(raw_stream=False, error="", last_saved_path=None)
        steps = ready_steps() + [
            Step(15.4, 15.4),
            Step(15.5, 15.5),
            Step(15.6, 15.6, key=ord("q")),
            Step(15.7, 15.7, key=ord("q")),
        ]
        run, worker = self.run_steps(
            steps, delays={len(ready_steps()): 100}, record=True, recording_writer=writer
        )
        written_at = [round(call.args[1], 1) for call in writer.write.call_args_list]
        self.assertIn(15.5, written_at)
        self.assertIn(15.6, written_at)
        self.assertEqual(run.attempts[-1].count, 1)

    def test_unchanged_preview_is_reused_while_keyboard_remains_responsive(self):
        steps = [
            Step(10 + index / 100, 10, key=ord("q") if index == 9 else -1) for index in range(10)
        ]
        scenario = StationScenario(self, steps)
        scenario.frames = [scenario.frames[0]] * len(steps)
        worker = DeferredWorker(scenario, delays={0: 100})

        def install(stack, state):
            stack.enter_context(
                patch("sport_vision.cli.gym_station.PoseWorker", return_value=nullcontext(worker))
            )

        run = scenario.run(install, automatic=False)
        self.assertEqual(run.scenario.index, len(steps))
        self.assertEqual(len(run.scenario.shown), len(steps))
        self.assertEqual(len(run.overlays), 1)
        self.assertEqual(worker.submitted, [0])

    def test_cached_result_page_keeps_final_score_while_camera_continues(self):
        run, worker = self.run_steps(
            ready_steps()
            + [
                Step(15.4, 15.4, key=ord("q")),
                Step(15.5, 15.5),
                Step(15.6, 15.6),
                Step(15.7, 15.7, key=ord("q")),
            ]
        )
        results = [lines for lines in run.overlays if any("已确认：1 次" in line for line in lines)]
        self.assertEqual(len(results), 1)
        self.assertEqual(run.attempts[-1].count, 1)
        self.assertEqual(run.scenario.index, len(run.scenario.steps))


class GymCameraLoopTests(unittest.TestCase):
    def run_steps(self, steps, **kwargs):
        return StationScenario(self, steps).run(install_worker, **kwargs)

    @staticmethod
    def rows(run):
        with closing(sqlite3.connect(run.records.path)) as connection:
            return connection.execute(
                "SELECT count, status FROM attempts ORDER BY attempt_id"
            ).fetchall()

    def test_deadline_frame_skips_marker_check_and_pose_model(self):
        steps = ready_steps()
        steps.extend(Step(15 + tenth / 10, 15 + tenth / 10) for tenth in range(4, 11))
        deadline_index = len(steps)
        steps.append(
            Step(
                16.1,
                16.1,
                key=ord("q"),
                marker_issue="Camera moved",
                inference_error=AssertionError("Model must not run after the deadline"),
            )
        )
        run = self.run_steps(steps)
        self.assertNotIn(deadline_index, run.marker_checks)
        self.assertNotIn(deadline_index, run.detections)
        self.assertEqual(self.rows(run), [(1, "completed")])
        self.assertEqual(run.attempts[-1].reason, "")

    def test_standby_region_selection_is_applied_and_running_r_is_ignored(self):
        selected = CameraRegion((300, 200), (60, 60, 230, 180), (125, 120, 175, 160))
        outside = pose(shift=150)
        steps = [Step(10, 10, key=ord("r")), Step(10.1, 10.1, key=ord(" "))]
        steps.extend(
            Step(
                10.1 + tenth / 10,
                10.1 + tenth / 10,
                key=ord("r") if tenth == 10 else -1,
                poses=[pose(), outside],
            )
            for tenth in range(1, 52)
        )
        steps.extend(
            (
                Step(15.3, 15.3, key=ord("r"), poses=[pose(up=True), outside]),
                Step(15.4, 15.4, poses=[outside, pose(up=True)]),
                Step(15.5, 15.5, key=ord("q")),
                Step(15.6, 15.6, key=ord("q")),
            )
        )
        run = self.run_steps(steps, selected=selected)
        run.selector.assert_called_once()
        self.assertEqual(len(run.attempts), 2)
        self.assertEqual(run.attempts[-1].tracker.motion_zone, selected.motion_zone)
        self.assertEqual(run.attempts[-1].tracker.hip_zone, selected.hip_zone)
        self.assertEqual(self.rows(run), [(1, "early_stop")])

    def test_result_page_region_selection_creates_a_fresh_standby_attempt(self):
        selected = CameraRegion((300, 200), (20, 60, 240, 180), (120, 120, 180, 160))
        run = self.run_steps(
            ready_steps()
            + [
                Step(15.4, 15.4, key=ord("q")),
                Step(15.5, 15.5, key=ord("r")),
                Step(15.6, 15.6, key=ord("q")),
            ],
            selected=selected,
        )
        run.selector.assert_called_once()
        self.assertEqual(self.rows(run), [(1, "early_stop")])
        self.assertEqual(len(run.attempts), 2)
        fresh = run.attempts[-1]
        self.assertEqual(fresh.tracker.motion_zone, selected.motion_zone)
        self.assertIsNone(fresh.started_at)
        self.assertIsNone(fresh.attempt_id)

    def test_storage_error_locks_result_even_after_expiry_or_restart_keys(self):
        selected = CameraRegion((300, 200), (20, 60, 240, 180), (120, 120, 180, 160))
        run = self.run_steps(
            ready_steps()
            + [
                Step(15.4, 15.4, key=ord("q")),
                Step(30, 30, key=ord(" ")),
                Step(30.1, 30.1, key=ord("r")),
                Step(30.2, 30.2, key=ord("q")),
            ],
            selected=selected,
            finish_error=sqlite3.OperationalError("Disk full"),
        )
        self.assertEqual(run.starts.call_count, 1)
        self.assertEqual(len(run.attempts), 1)
        run.selector.assert_not_called()
        self.assertEqual((run.attempts[-1].status, run.attempts[-1].count), ("storage_error", 1))
        self.assertTrue(any("成绩保存失败" in lines for lines in run.overlays))

    def test_result_exit_waits_for_final_speech_before_context_closes(self):
        run = self.run_steps(
            ready_steps()
            + [
                Step(15.4, 15.4, key=ord("q")),
                Step(15.5, 15.5, key=ord("q")),
            ],
            silent=False,
        )
        finishes = [
            index
            for index, event in enumerate(run.events)
            if event[0] == "speech_play" and event[1].startswith("停止")
        ]
        self.assertEqual(len(finishes), 1)
        self.assertIn("本次已确认1个仰卧起坐", run.events[finishes[0]][1])
        wait_index = run.events.index(("speech_wait", None))
        exit_index = run.events.index(("speech_exit", None))
        self.assertLess(finishes[0], wait_index)
        self.assertLess(wait_index, exit_index)

    def test_cancelled_inference_preserves_score_and_never_infers_next_frame(self):
        steps = ready_steps() + [
            Step(15.4, 15.4, key=ord("q"), inference_error=InferenceCancelled(ord("q"))),
            Step(
                15.5,
                15.5,
                key=ord("q"),
                inference_error=AssertionError("No inference after operator cancellation"),
            ),
        ]
        run = self.run_steps(steps)
        self.assertEqual(self.rows(run), [(1, "early_stop")])
        self.assertEqual(run.attempts[-1].count, 1)
        self.assertIn(len(steps) - 2, run.detections)
        self.assertNotIn(len(steps) - 1, run.detections)

    def test_model_timeout_keeps_confirmed_score_and_records_interruption(self):
        run = self.run_steps(
            ready_steps()
            + [
                Step(15.4, 15.4, inference_error=PoseWorkerError("Pose inference timed out")),
                Step(15.5, 15.5, key=ord("q")),
            ]
        )
        self.assertEqual(self.rows(run), [(1, "equipment_interrupted")])
        self.assertIn("Pose inference timed out", run.attempts[-1].reason)
        self.assertEqual(run.attempts[-1].count, 1)

    def test_cancelled_inference_during_preparation_never_creates_a_zero_score(self):
        run = self.run_steps(
            [
                Step(10, 10, key=ord(" ")),
                Step(10.1, 10.1, key=ord("q"), inference_error=InferenceCancelled(ord("q"))),
                Step(10.2, 10.2, key=ord("q")),
            ]
        )
        self.assertEqual(self.rows(run), [])
        run.starts.assert_not_called()
        self.assertIsNone(run.attempts[-1].started_at)
        self.assertEqual(run.attempts[-1].status, "early_stop")
        self.assertTrue(any("未开测，无成绩" in lines for lines in run.overlays))

    def test_model_timeout_during_preparation_never_creates_a_zero_score(self):
        run = self.run_steps(
            [
                Step(10, 10, key=ord(" ")),
                Step(10.1, 10.1, inference_error=PoseWorkerError("Pose initialization timed out")),
                Step(10.2, 10.2, key=ord("q")),
            ]
        )
        self.assertEqual(self.rows(run), [])
        run.starts.assert_not_called()
        self.assertIsNone(run.attempts[-1].started_at)
        self.assertEqual(run.attempts[-1].status, "equipment_interrupted")
        self.assertTrue(any("未开测，无成绩" in lines for lines in run.overlays))


if __name__ == "__main__":
    unittest.main()
