"""Live preview must advance independently of pull-up model completion."""

from contextlib import ExitStack, nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from sport_vision.camera.camera_frames import CameraFrame
from sport_vision.cli.pullup_demo import run
from sport_vision.exercises.pullup_session import Observation, PullUpConfig, PullUpSession
from sport_vision.vision.pullup_vision import BarLine
from sport_vision.vision.pullup_worker import BarSnapshot, PullUpAnalysis, PullUpSnapshot


class FakeClock:
    iteration = 0

    def now(self):
        return 100 + self.iteration * 0.05


class FakeFeed:
    error = ""
    fps = 50

    def __init__(self, clock, reconnect_at=None, early_top_sequence=None):
        self.clock = clock
        self.reconnect_at = reconnect_at
        self.early_top_sequence = early_top_sequence
        self.samples = {}

    @property
    def latest(self):
        index = self.clock.iteration
        if index not in self.samples:
            image = np.full((90, 120, 3), index, np.uint8)
            stream_id = 2 if self.reconnect_at is not None and index >= self.reconnect_at else 1
            received_at = self.clock.now()
            self.samples[index] = CameraFrame(
                received_at + (0.2 if index == self.early_top_sequence else 0),
                image,
                received_at=received_at,
                stream_id=stream_id,
                sequence=index,
                source_pts=9000 + index * 4500,
                time_base="1/90000",
            )
        return self.samples[index]


class SlowVision:
    """Deterministic 1-active/1-latest fake, each inference takes 3 GUI ticks."""

    def __init__(self, clock, stale_result=None, release_after=None, early_top_sequence=None):
        self.clock = clock
        self.bar = BarSnapshot()
        self.chin = self.landmarks = None
        self.active = self.pending = None
        self.stats = {"skipped": 0}
        self.results = []
        self.calibrations = []
        self.resets = 0
        self.stale_result = stale_result
        self.release_after = release_after
        self.early_top_sequence = early_top_sequence

    def reset(self):
        self.resets += 1
        self.active = self.pending = None
        self.chin = self.landmarks = None

    def set_bar(self, line, frame, *, region=None):
        self.reset()
        self.bar = BarSnapshot(line, frame.shape[:2], region=region)
        self.calibrations.append(line)

    def invalidate(self, issue):
        self.reset()
        self.bar = replace(self.bar, failed=True, issue=issue)

    def submit(self, frame, timestamp_ms, now, *, running=False, metadata=None):
        if self.bar.failed:
            return
        request = SimpleNamespace(
            frame=frame,
            timestamp_ms=timestamp_ms,
            metadata=metadata,
            now=now,
            running=running,
            ready=self.clock.iteration + 3,
        )
        if self.active is None:
            self.active = request
        else:
            if self.pending is not None:
                self.stats["skipped"] += 1
            self.pending = request

    def take_result(self):
        if self.active is None or self.clock.iteration < self.active.ready:
            return None
        result = self.active
        self.active, self.pending = self.pending, None
        if self.active is not None:
            self.active.ready = self.clock.iteration + 3
        first = not self.results
        released = self.release_after is not None and result.now >= self.release_after
        early_top = result.metadata.sequence == self.early_top_sequence
        observation = Observation(
            present=True,
            occupied=True,
            raised=first,
            valid=not released,
            hanging=not first and not result.running and not early_top,
            bottom=not first and not result.running and not early_top,
            top=(result.running or early_top) and not released,
            released=released,
            target_id=1,
        )
        self.landmarks = (result.timestamp_ms,)
        if len(self.results) == self.stale_result:
            result.metadata.received_at = self.clock.now() - 2
        result.poses = PullUpAnalysis(observation, PullUpSnapshot(self.bar, None, self.landmarks))
        result.consumed_at = self.clock.now()
        result.raise_for_error = lambda: None
        self.results.append(result)
        return result

    def pending_before(self, timestamp_ms):
        return any(
            item is not None and item.timestamp_ms <= timestamp_ms
            for item in (self.active, self.pending)
        )


class PullUpCameraTests(unittest.TestCase):
    def scenario(
        self,
        *,
        keys=None,
        reconnect_at=None,
        stale_result=None,
        release_after=None,
        cues=None,
        early_top_sequence=None,
    ):
        clock = FakeClock()
        feed = FakeFeed(clock, reconnect_at, early_top_sequence)
        vision = SlowVision(clock, stale_result, release_after, early_top_sequence)
        session = PullUpSession(
            replace(PullUpConfig(), raise_seconds=0, ready_seconds=0, top_seconds=0)
        )
        recorder = Mock(raw_stream=True)
        if cues is not None:
            speaker = Mock(busy=False, failed=False)
            speaker.play.side_effect = speaker.play_countdown.side_effect = lambda text: (
                cues.append((clock.iteration, text))
            )
            recorder.finish.side_effect = lambda: cues.append((clock.iteration, "录像收尾"))
        keys = keys or {24: ord("q"), 26: ord("q")}
        shown = []
        annotations = []

        def wait_key(delay):
            index = clock.iteration
            clock.iteration += 1
            if clock.iteration > 60:
                self.fail("引体向上实时循环没有响应结束按键")
            return keys.get(index, -1)

        def overlay(frame, snapshot, session, now):
            annotations.append((int(frame[0, 0, 0]), snapshot.landmarks))

        args = SimpleNamespace(
            camera="rtsp://camera/live",
            record=True,
            model=Path("pose"),
            face_model=Path("face"),
            silent=cues is None,
            video=None,
            output=None,
            preview=True,
            bar_line=(5, 20, 115, 20),
            test_region=(5, 10, 115, 80),
        )
        with ExitStack() as stack:
            camera = stack.enter_context(
                patch("sport_vision.cli.pullup_demo.CameraFeed", return_value=nullcontext(feed))
            )
            recording = stack.enter_context(
                patch("sport_vision.cli.pullup_demo.AttemptVideo", return_value=recorder)
            )
            stack.enter_context(
                patch(
                    "sport_vision.cli.pullup_demo.QueuedPullUpVision",
                    return_value=nullcontext(vision),
                )
            )
            sync = stack.enter_context(patch("sport_vision.cli.pullup_demo.PullUpVision"))
            stack.enter_context(
                patch("sport_vision.cli.pullup_demo.PullUpSession", return_value=session)
            )
            stack.enter_context(
                patch("sport_vision.cli.pullup_demo.monotonic", side_effect=clock.now)
            )
            if cues is not None:
                stack.enter_context(
                    patch(
                        "sport_vision.cli.pullup_demo.CameraSpeech",
                        return_value=nullcontext(speaker),
                    )
                )
            stack.enter_context(patch("sport_vision.cli.pullup_demo.open_preview"))
            stack.enter_context(patch("sport_vision.cli.pullup_demo.overlay", side_effect=overlay))
            stack.enter_context(
                patch(
                    "sport_vision.cli.pullup_demo.select_bar", return_value=BarLine(5, 30, 115, 30)
                )
            )
            stack.enter_context(
                patch(
                    "sport_vision.cli.pullup_demo.cv2.imshow",
                    side_effect=lambda _, frame: shown.append(int(frame[0, 0, 0])),
                )
            )
            stack.enter_context(
                patch("sport_vision.cli.pullup_demo.cv2.waitKey", side_effect=wait_key)
            )
            stack.enter_context(
                patch("sport_vision.cli.pullup_demo.cv2.getWindowProperty", return_value=1)
            )
            stack.enter_context(patch("sport_vision.cli.pullup_demo.cv2.destroyAllWindows"))
            stack.enter_context(patch("builtins.print"))
            run(args)
            camera.assert_called_once_with(args.camera, retry=True)
            self.assertIs(recording.call_args.kwargs["camera"], feed)
            sync.assert_not_called()
        return session, vision, recorder, shown, annotations

    def test_slow_model_does_not_stall_preview_or_recording_and_notes_use_source_frame(self):
        session, vision, recorder, shown, annotations = self.scenario()
        self.assertEqual(session.count, 1)
        self.assertEqual(session.reason, "manual")
        self.assertEqual(shown, list(range(27)))
        self.assertEqual(vision.bar.region, (5, 10, 115, 80))
        self.assertGreater(
            recorder.write.call_count, sum(result.running for result in vision.results)
        )
        self.assertTrue(all(points is None for _, points in annotations))
        notes = [call for call in recorder.note.call_args_list if call.kwargs.get("final") is False]
        start = 100 + session.started_at
        results = [
            result
            for result in vision.results
            if not (result.metadata.received_at < start <= result.consumed_at)
        ]
        self.assertEqual(len(notes), len(results))
        for note, result in zip(notes, results):
            self.assertIs(note.kwargs["frame"], result.metadata)
            self.assertEqual(note.args[0], result.metadata[0])
        recorder.start.assert_called_once_with(100 + session.started_at, "pullups")
        self.assertGreaterEqual(recorder.write.call_args_list[0].args[1], 100 + session.started_at)
        self.assertTrue(any("手动结束时仍有待识别画面" in reason for reason in session.reviews))

    def test_source_reconnect_invalidates_calibration_and_cannot_add_late_count(self):
        session, vision, _, shown, _ = self.scenario(reconnect_at=5, keys={7: ord("q")})
        self.assertEqual(session.count, 0)
        self.assertEqual(session.reason, "equipment_interrupted")
        self.assertTrue(vision.bar.failed)
        self.assertEqual(len(vision.results), 1)
        self.assertEqual(shown, list(range(8)))

    def test_remarking_bar_before_start_cancels_old_observation_generation(self):
        session, vision, _, _, _ = self.scenario(keys={2: ord("b"), 8: ord("q"), 10: ord("q")})
        self.assertEqual(len(vision.calibrations), 2)
        self.assertEqual(vision.bar.line, BarLine(5, 30, 115, 30))
        self.assertEqual(vision.results[0].metadata.sequence, 3)
        self.assertEqual(session.count, 0)

    def test_old_initialization_result_does_not_start_test(self):
        session, _, recorder, _, _ = self.scenario(stale_result=0)
        self.assertIsNone(session.started_at)
        self.assertEqual(session.count, 0)
        recorder.start.assert_not_called()

    def test_old_running_result_interrupts_without_adding_count(self):
        session, _, _, _, _ = self.scenario(stale_result=6)
        self.assertIsNotNone(session.started_at)
        self.assertEqual(session.count, 0)
        self.assertEqual(session.reason, "equipment_interrupted")
        self.assertTrue(any("识别结果延迟过大" in reason for reason in session.reviews))

    def test_future_mapped_frame_received_before_start_is_ignored(self):
        session, vision, recorder, _, _ = self.scenario(early_top_sequence=14)
        early = next(result for result in vision.results if result.metadata.sequence == 14)
        start = 100 + session.started_at
        self.assertLess(early.metadata.received_at, start)
        self.assertGreater(early.metadata[0], start)
        self.assertEqual(session.count, 1)
        self.assertTrue(
            all(
                note.kwargs.get("frame") is not early.metadata
                for note in recorder.note.call_args_list
            )
        )

    def test_start_and_final_cues_precede_recording_cleanup(self):
        cues = []
        session, _, _, _, _ = self.scenario(release_after=1.2, keys={50: ord("q")}, cues=cues)
        self.assertEqual(session.reason, "released")
        self.assertEqual(session.count, 1)
        expected = ["请双手正握横杠，伸直双臂悬垂", "预备", "开始", "1"]
        self.assertEqual([text for _, text in cues[:4]], expected)
        self.assertGreaterEqual(cues[2][0] - cues[1][0], 10)
        self.assertLessEqual(cues[2][0] - cues[1][0], 20)
        self.assertIn("测试结束，本次完成1个引体向上", cues[4][1])
        self.assertEqual(cues[5][1], "录像收尾")


if __name__ == "__main__":
    unittest.main()
