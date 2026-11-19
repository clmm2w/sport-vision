"""Exercise the live camera loop without a physical camera, GUI or speech."""

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from sport_vision.cli.situp_demo import process_camera
from sport_vision.camera.camera_frames import CameraFrame
from sport_vision.vision.pose_worker import InferenceCancelled, PoseWorkerError, PoseResult
from sport_vision.application.situp_camera import CameraAttempt
from sport_vision.exercises.situp_counter import Landmark
from sport_vision.media.situp_recording import AttemptVideo
from tests.helpers.poses import pose


def step(
    now,
    *,
    captured_at=None,
    up=False,
    key=-1,
    fault="",
    processed_at=None,
    poses=None,
    pose_error=None,
):
    return SimpleNamespace(
        now=now,
        captured_at=captured_at,
        up=up,
        key=key,
        fault=fault,
        processed_at=processed_at,
        poses=poses,
        pose_error=pose_error,
    )


class CameraLoopTests(unittest.TestCase):
    def test_raw_recording_starts_in_preparation_and_keeps_final_count_in_timeline(self):
        initial = MagicMock(raw_stream=True, error="", last_saved_path=None)
        active = MagicMock(raw_stream=True, error="", last_saved_path=Path("original.mp4"))
        run = self.run_camera(
            self.first_rep()
            + [step(10.5, captured_at=10.5, key=ord("q")), step(10.6, key=ord("q"))],
            record=True,
            recording_writers=[initial, active],
        )
        active.start.assert_called()
        self.assertTrue(active.write.called)
        final = [call for call in active.note.call_args_list if call.kwargs.get("final")]
        self.assertTrue(final)
        self.assertEqual(final[-1].kwargs["count"], run.session.snapshot(10.6).result.count)
        self.assertEqual(run.save_result.call_args.kwargs["video_path"], Path("original.mp4"))

    def run_camera(
        self,
        steps,
        *,
        silent=True,
        record=False,
        review_mode=False,
        recording_writers=None,
        prep_seconds=0,
        basic_mode=False,
        queued=False,
        delays=None,
        reconnect_at=None,
    ):
        scenario = SimpleNamespace(index=0, now=steps[0].now)
        sessions = []
        detections = []
        overlays = []
        raw = np.zeros((200, 300, 3), dtype=np.uint8)
        packets = [
            CameraFrame(
                s.captured_at,
                raw.copy(),
                received_at=s.now,
                stream_id="b" if reconnect_at is not None and i >= reconnect_at else "a",
                sequence=i,
                source_pts=i * 2,
                time_base=(1, 100),
            )
            if s.captured_at is not None
            else None
            for i, s in enumerate(steps)
        ]

        class Feed:
            @property
            def latest(self):
                if queued:
                    return packets[scenario.index]
                captured_at = steps[scenario.index].captured_at
                return (captured_at, raw) if captured_at is not None else None

            @property
            def error(self):
                return steps[scenario.index].fault

        def make_session(hip_zone, motion_zone, **options):
            session = CameraAttempt(
                hip_zone, motion_zone, prep_seconds=prep_seconds, test_seconds=1, **options
            )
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

        class DeferredWorker:
            generation = 0

            def __init__(self):
                self.requests, self.delivered, self.submitted = [], [], []

            @property
            def stats(self):
                return dict(generation=self.generation, skipped=0)

            def submit(self, frame, timestamp_ms, metadata=None):
                current = steps[scenario.index]
                self.submitted.append(scenario.index)
                poses = current.poses if current.poses is not None else [pose(up=current.up)]
                result = PoseResult(
                    len(self.submitted),
                    self.generation,
                    frame,
                    timestamp_ms,
                    metadata,
                    poses,
                    current.pose_error,
                    scenario.now,
                    scenario.now,
                    scenario.now,
                )
                self.requests.append(
                    (scenario.index + (delays or {}).get(scenario.index, 1), result)
                )

            def take_result(self):
                if self.requests and self.requests[0][0] <= scenario.index:
                    _, result = self.requests.pop(0)
                    self.delivered.append(result)
                    return result

            def pending_before(self, timestamp_ms):
                return any(result.timestamp_ms <= timestamp_ms for _, result in self.requests)

            def flush(self):
                self.generation += 1
                self.requests.clear()

        worker = DeferredWorker() if queued else SimpleNamespace(infer=detect)

        speech = MagicMock()
        printer = MagicMock()
        with (
            patch("sport_vision.cli.situp_demo.CameraFeed", return_value=nullcontext(Feed())),
            patch("sport_vision.cli.situp_demo.PoseWorker", return_value=nullcontext(worker)),
            patch("sport_vision.cli.situp_demo.CameraAttempt", side_effect=make_session),
            patch("sport_vision.exercises.tracking.READY_SECONDS", 0),
            patch(
                "sport_vision.cli.situp_demo.CameraSpeech", return_value=nullcontext(speech)
            ) as speech_factory,
            patch("sport_vision.cli.situp_demo.monotonic", side_effect=lambda: scenario.now),
            patch("sport_vision.cli.situp_demo.detect_poses", side_effect=detect),
            patch("sport_vision.cli.situp_demo.AttemptVideo") as recording,
            patch(
                "sport_vision.cli.situp_demo.save_camera_result",
                return_value=Path("test-result.json"),
            ) as save_result,
            patch("sport_vision.cli.situp_demo.open_preview"),
            patch(
                "sport_vision.cli.situp_demo.draw_overlay",
                side_effect=lambda frame, landmarks, lines: overlays.append(list(lines)),
            ),
            patch("sport_vision.cli.situp_demo.cv2.imshow"),
            patch("sport_vision.cli.situp_demo.cv2.waitKey", side_effect=wait_key),
            patch("sport_vision.cli.situp_demo.cv2.getWindowProperty", return_value=1),
            patch("sport_vision.cli.situp_demo.cv2.destroyAllWindows"),
            patch("builtins.print", printer),
        ):
            if recording_writers is not None:
                recording.side_effect = recording_writers
            process_camera(
                0,
                Path("fake-model.task"),
                silent=silent,
                record=record,
                review_mode=review_mode,
                basic_mode=basic_mode,
            )
        return SimpleNamespace(
            session=sessions[-1],
            detections=detections,
            overlays=overlays,
            speech=speech,
            speech_factory=speech_factory,
            printer=printer,
            recording=recording.return_value,
            save_result=save_result,
            worker=worker,
        )

    def test_queued_preview_and_q_continue_during_slow_model(self):
        run = self.run_camera(
            self.first_rep()
            + [step(10.5, captured_at=10.5, key=ord("q")), step(10.6, key=ord("q"))],
            queued=True,
            delays={1: 100},
        )
        self.assertEqual(run.session.snapshot(10.6).end_reason, "early_stop")
        self.assertFalse(run.worker.delivered)
        self.assertFalse(run.worker.requests)
        self.assertNotIn(6, run.worker.submitted)

    def test_queued_predeadline_result_is_scored_after_wall_deadline(self):
        steps = [
            step(10, captured_at=10, key=ord(" ")),
            step(10.1, captured_at=10.1),
            step(10.2, captured_at=10.2),
        ]
        steps += [step(10 + i / 10, captured_at=10 + i / 10) for i in range(3, 11)]
        steps += [
            step(11.1, captured_at=11.1, up=True),
            step(11.19, captured_at=11.19, up=True),
            step(11.21, captured_at=11.21),
            step(11.3, captured_at=11.3, key=ord("q")),
        ]
        run = self.run_camera(steps, queued=True, delays={12: 2})
        state = run.session.snapshot(11.3)
        self.assertEqual(state.result.count, 1)
        self.assertEqual(state.end_reason, "completed")
        self.assertNotIn(13, run.worker.submitted)
        self.assertEqual(run.worker.delivered[-1].metadata.source_pts, 24)

    def test_queued_reconnect_discards_old_result_and_stops_test(self):
        run = self.run_camera(
            self.first_rep() + [step(10.5, captured_at=10.5, key=ord("q"))],
            queued=True,
            reconnect_at=4,
        )
        state = run.session.snapshot(10.5)
        self.assertEqual(state.end_reason, "equipment_interrupted")
        self.assertTrue(any("重新连接" in reason for reason in state.review_reasons))
        self.assertFalse(run.worker.requests)

    def test_queued_raw_notes_retain_frame_pts(self):
        initial = MagicMock(raw_stream=True, error="", last_saved_path=None)
        active = MagicMock(raw_stream=True, error="", last_saved_path=Path("original.mp4"))
        self.run_camera(
            self.first_rep()
            + [step(10.5, captured_at=10.5, key=ord("q")), step(10.6, key=ord("q"))],
            queued=True,
            record=True,
            recording_writers=[initial, active],
        )
        observations = [call for call in active.note.call_args_list if "frame" in call.kwargs]
        self.assertTrue(observations)
        self.assertEqual(observations[-1].kwargs["frame"].source_pts, 8)
        self.assertEqual(observations[-1].args[0], 10.4)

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
        run = self.run_camera(
            self.first_rep()
            + [
                step(10.5, fault="Camera disconnected"),
                step(10.6, fault="Camera disconnected", key=ord("q")),
            ],
            silent=False,
        )
        result = run.session.snapshot(10.6)
        self.assertEqual(
            (result.phase, result.result.count, result.end_reason),
            ("finished", 1, "equipment_interrupted"),
        )
        self.assertIn("Camera disconnected", result.review_reasons)
        self.assertEqual(run.detections, [0, 1, 2, 3, 4])
        self.assertTrue(any("已确认成绩：1次仰卧起坐" in lines for lines in run.overlays))
        spoken = [call.args[0] for call in run.speech.play.call_args_list]
        self.assertEqual(sum("本次已确认1个" in cue for cue in spoken), 1)
        self.assertTrue(any("设备中断" in cue for cue in spoken))

    def test_q_finishes_before_processing_any_further_camera_frame(self):
        run = self.run_camera(
            self.first_rep()
            + [
                step(10.5, captured_at=10.5, up=True, key=ord("q")),
                step(10.6, captured_at=10.6, key=ord("q")),
            ]
        )
        result = run.session.snapshot(10.6)
        self.assertEqual((result.result.count, result.end_reason), (1, "early_stop"))
        self.assertEqual(run.detections, [0, 1, 2, 3, 4, 5])
        self.assertTrue(any("已确认成绩：1次仰卧起坐" in lines for lines in run.overlays))

    def test_same_captured_frame_is_not_inferred_or_recorded_twice(self):
        run = self.run_camera(
            [
                step(10, captured_at=10, key=ord(" ")),
                step(10.1, captured_at=10.1),
                step(10.2, captured_at=10.1),
                step(10.3, captured_at=10.1, key=ord("q")),
                step(10.4, captured_at=10.4, key=ord("q")),
            ],
            record=True,
        )
        self.assertEqual(run.detections, [0, 1])
        self.assertEqual(run.recording.write.call_count, 1)

    def test_bystander_order_does_not_select_the_wrong_person(self):
        outside = [Landmark(point.x + 300, point.y, point.visibility) for point in pose(up=True)]
        run = self.run_camera(
            [
                step(10, captured_at=10, key=ord(" "), poses=[outside, pose()]),
                step(10.1, captured_at=10.1, poses=[pose(), outside]),
                step(10.2, captured_at=10.2, poses=[outside, pose(up=True)]),
                step(10.3, captured_at=10.3, poses=[pose(up=True), outside], key=ord("q")),
                step(10.4, key=ord("q")),
            ]
        )
        result = run.session.snapshot(10.4)
        self.assertEqual(result.result.count, 1)
        self.assertEqual(result.review_reasons, ())
        self.assertEqual(result.end_reason, "early_stop")

    def test_bystander_entering_area_ends_test_before_adding_rep(self):
        intruder = [Landmark(point.x + 30, point.y, point.visibility) for point in pose(up=True)]
        run = self.run_camera(
            [
                step(10, captured_at=10, key=ord(" ")),
                step(10.1, captured_at=10.1),
                step(10.2, captured_at=10.2, up=True),
                step(10.3, captured_at=10.3, poses=[pose(up=True), intruder]),
                step(10.4, key=ord("q")),
            ],
            record=True,
        )
        result = run.session.snapshot(10.4)
        self.assertEqual(result.result.count, 0)
        self.assertEqual(result.end_reason, "retake_required")
        self.assertTrue(any("需要重测" in lines for lines in run.overlays))
        self.assertEqual(run.recording.write.call_count, 3)
        self.assertAlmostEqual(run.recording.write.call_args.args[1], 10.3)

    def test_cannot_change_region_during_running_attempt(self):
        with patch("sport_vision.vision.situp_region.CameraRegion.select") as select:
            self.run_camera(
                [
                    step(10, captured_at=10, key=ord(" ")),
                    step(10.1, captured_at=10.1, key=ord("r")),
                    step(10.2, captured_at=10.2, key=ord("q")),
                    step(10.3, key=ord("q")),
                ]
            )
        select.assert_not_called()

    def test_r_in_standby_does_not_open_selection_and_uses_whole_frame(self):
        with patch("sport_vision.vision.situp_region.CameraRegion.select") as select:
            run = self.run_camera(
                [
                    step(10, captured_at=10, key=ord("r")),
                    step(10.1, captured_at=10.1, key=ord(" ")),
                    step(10.2, captured_at=10.2),
                    step(10.3, captured_at=10.3, up=True),
                    step(10.4, captured_at=10.4, up=True, key=ord("q")),
                    step(10.5, key=ord("q")),
                ]
            )
        select.assert_not_called()
        self.assertEqual(run.session.tracker.motion_zone, (0, 0, 299, 199))
        self.assertEqual(run.session.snapshot(10.5).result.count, 1)

    def test_silent_does_not_initialize_speech(self):
        run = self.run_camera(
            [
                step(10, captured_at=10, key=ord(" ")),
                step(10.1, captured_at=10.1, key=ord("q")),
                step(10.2, key=ord("q")),
            ]
        )
        run.speech_factory.assert_not_called()

    def test_model_timeout_preserves_score_and_waits_for_final_speech(self):
        run = self.run_camera(
            self.first_rep()
            + [
                step(
                    10.5, captured_at=10.5, pose_error=PoseWorkerError("Pose inference timed out")
                ),
                step(10.6, key=ord("q")),
            ],
            silent=False,
        )
        result = run.session.snapshot(10.6)
        self.assertEqual((result.result.count, result.end_reason), (1, "equipment_interrupted"))
        self.assertIn("Pose inference timed out", result.review_reasons)
        run.speech.wait.assert_called_once()

    def test_model_cancel_keeps_score_and_does_not_process_a_new_frame(self):
        run = self.run_camera(
            self.first_rep()
            + [
                step(10.5, captured_at=10.5, pose_error=InferenceCancelled(ord("q"))),
                step(10.6, captured_at=10.6, key=ord("q")),
            ]
        )
        result = run.session.snapshot(10.6)
        self.assertEqual((result.result.count, result.end_reason), (1, "early_stop"))
        self.assertEqual(run.detections, [0, 1, 2, 3, 4, 5])

    def test_model_timeout_before_ready_has_no_score(self):
        run = self.run_camera(
            [
                step(10, captured_at=10, key=ord(" ")),
                step(
                    10.1,
                    captured_at=10.1,
                    pose_error=PoseWorkerError("Pose initialization timed out"),
                ),
                step(10.2, key=ord("q")),
            ]
        )
        result = run.session.snapshot(10.2)
        self.assertFalse(result.test_started)
        self.assertEqual(result.end_reason, "equipment_interrupted")
        self.assertTrue(any("未开测，无成绩" in lines for lines in run.overlays))
        run.save_result.assert_called_once()
        self.assertFalse(run.save_result.call_args.args[1].test_started)

    def test_review_mode_never_labels_or_speaks_observations_as_confirmed_scores(self):
        run = self.run_camera(
            self.first_rep()
            + [
                step(10.5, key=ord("q")),
                step(10.6, key=ord("q")),
            ],
            review_mode=True,
            silent=False,
        )
        state = run.session.snapshot(10.6)
        self.assertTrue(state.test_started)
        self.assertEqual(state.result.count, 1)
        self.assertTrue(any("待复核动作数：1" in line for lines in run.overlays for line in lines))
        self.assertFalse(any("已确认成绩" in line for lines in run.overlays for line in lines))
        spoken = [call.args[0] for call in run.speech.play.call_args_list]
        self.assertTrue(any("需人工复核" in cue for cue in spoken))
        self.assertFalse(any("本次已确认" in cue for cue in spoken))
        self.assertTrue(run.save_result.call_args.kwargs["review_mode"])

    def test_ready_timeout_is_saved_with_no_score(self):
        run = self.run_camera(
            [
                step(10, captured_at=10, key=ord(" ")),
                step(10.1, captured_at=10.1, up=True),
                step(30.2, captured_at=30.2, up=True),
                step(30.3, key=ord("q")),
            ]
        )
        run.save_result.assert_called_once()
        state = run.save_result.call_args.args[1]
        self.assertEqual(state.end_reason, "not_ready")
        self.assertFalse(state.test_started)

    def test_preparation_and_unready_wait_are_recorded_before_timeout(self):
        with TemporaryDirectory() as directory:
            writers = [AttemptVideo(Path(directory)) for _ in range(2)]
            run = self.run_camera(
                [
                    step(10, captured_at=10, key=ord(" ")),
                    step(10.1, captured_at=10.1, up=True),
                    step(15.1, captured_at=15.1, up=True),
                    step(35.2, captured_at=35.2, up=True),
                    step(35.3, key=ord("q")),
                ],
                record=True,
                recording_writers=writers,
                prep_seconds=5,
            )
            saved = run.save_result.call_args
            self.assertFalse(saved.args[1].test_started)
            self.assertEqual(saved.args[1].end_reason, "not_ready")
            self.assertEqual(saved.kwargs["video_error"], "")
            path = saved.kwargs["video_path"]
            self.assertTrue(path.is_file())
            AttemptVideo._validate_video(path)
            self.assertIsNone(writers[0].last_path)  # Idle preview never records.
            self.assertTrue(any("准备：" in line for lines in run.overlays for line in lines))
            finished = [lines for lines in run.overlays if "未开测，无成绩" in lines]
            self.assertTrue(any("躯干角度" in line for lines in finished for line in lines))
            self.assertTrue(any("录像已保存：" in line for lines in finished for line in lines))

    def test_cancel_while_waiting_saves_video_without_a_score(self):
        with TemporaryDirectory() as directory:
            writers = [AttemptVideo(Path(directory)) for _ in range(2)]
            run = self.run_camera(
                [
                    step(10, captured_at=10, key=ord(" ")),
                    step(10.1, captured_at=10.1, up=True, key=ord("q")),
                    step(10.2, key=ord("q")),
                ],
                record=True,
                recording_writers=writers,
            )
            saved = run.save_result.call_args
            self.assertFalse(saved.args[1].test_started)
            self.assertEqual(saved.args[1].end_reason, "early_stop")
            self.assertTrue(saved.kwargs["video_path"].is_file())

    def test_recording_still_requires_opt_in(self):
        run = self.run_camera(
            [
                step(10, captured_at=10, key=ord(" ")),
                step(10.1, captured_at=10.1, up=True, key=ord("q")),
                step(10.2, key=ord("q")),
            ]
        )
        run.recording.write.assert_not_called()

    def test_basic_camera_counts_full_frame_pauses_loss_and_saves_basic_mode(self):
        from tests.helpers.poses import core

        run = self.run_camera(
            [
                step(10, captured_at=10, key=ord(" ")),
                step(10.1, captured_at=10.1, poses=[core()]),
                step(10.3, captured_at=10.3, poses=[core()]),
                step(10.6, captured_at=10.6, poses=[core()]),
                step(10.7, captured_at=10.7, poses=[core()]),
                step(10.9, captured_at=10.9, poses=[core(up=True)]),
                step(11.2, captured_at=11.2, poses=[core()]),
                step(11.3, captured_at=11.3, poses=[]),
                step(11.4, key=ord("q")),
                step(11.5, key=ord("q")),
            ],
            basic_mode=True,
            record=True,
            silent=False,
        )
        saved = run.save_result.call_args
        self.assertTrue(saved.kwargs["basic_mode"])
        self.assertEqual(saved.args[1].result.count, 1)
        self.assertEqual(saved.args[1].end_reason, "early_stop")
        self.assertFalse(
            any(
                "选择测试区" in line or "已确认成绩" in line
                for lines in run.overlays
                for line in lines
            )
        )
        self.assertTrue(any("起坐次数：1" in line for lines in run.overlays for line in lines))
        self.assertTrue(
            any("本轮记录1次起坐动作" in call.args[0] for call in run.speech.play.call_args_list)
        )
        self.assertEqual(run.recording.write.call_args.args[0].shape, (200, 300, 3))

    def test_unstarted_next_attempt_cannot_link_the_previous_attempts_video(self):
        writers = [MagicMock() for _ in range(3)]
        for writer in writers:
            writer.last_saved_path = None
            writer.error = ""
        writers[1].last_saved_path = Path("previous-attempt.mp4")
        run = self.run_camera(
            self.first_rep()
            + [
                step(10.5, key=ord("q")),
                step(10.6, captured_at=10.6, key=ord(" ")),
                step(10.7, captured_at=10.7, up=True),
                step(30.7, captured_at=30.7, up=True),
                step(30.8, key=ord("q")),
            ],
            record=True,
            recording_writers=writers,
        )
        self.assertEqual(run.save_result.call_count, 2)
        first, second = run.save_result.call_args_list
        self.assertEqual(first.kwargs["video_path"], Path("previous-attempt.mp4"))
        self.assertIsNone(second.kwargs["video_path"])
        self.assertFalse(second.args[1].test_started)

    def test_postdeadline_capture_skips_slow_model_and_completes(self):
        run = self.run_camera(
            [
                step(10, captured_at=10, key=ord(" ")),
                step(10.1, captured_at=10.1),
                step(10.2, captured_at=10.2),
                step(10.4, captured_at=10.4),
                step(10.6, captured_at=10.6),
                step(10.8, captured_at=10.8),
                step(11, captured_at=11),
                step(11.2, captured_at=11.2, processed_at=20, key=ord("q")),
            ]
        )
        result = run.session.snapshot(11.2)
        self.assertNotIn(7, run.detections)
        self.assertEqual(result.end_reason, "completed")
        self.assertEqual(result.review_reasons, ())

    def test_predeadline_capture_is_accepted_after_wall_clock_deadline(self):
        for delivered_at in (10.95, 11.02):
            with self.subTest(delivered_at=delivered_at):
                run = self.run_camera(
                    [
                        step(10, captured_at=10, key=ord(" ")),
                        step(10.1, captured_at=10.1),
                        step(10.2, captured_at=10.2),
                        step(10.4, captured_at=10.4),
                        step(10.6, captured_at=10.6),
                        step(10.7, captured_at=10.7),
                        step(10.85, captured_at=10.85, up=True),
                        step(delivered_at, captured_at=10.95, processed_at=11.05, up=True),
                        step(11.1, captured_at=11.1, key=ord("q")),
                    ]
                )
                result = run.session.snapshot(11.1)
                self.assertEqual((result.result.count, result.end_reason), (1, "completed"))
                self.assertIn(7, run.detections)
                self.assertEqual(result.elapsed_seconds, 1)


if __name__ == "__main__":
    unittest.main()
