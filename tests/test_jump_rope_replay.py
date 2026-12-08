import json
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import av
import cv2
import numpy as np

from sport_vision.application.jump_rope import analyze_frames
from sport_vision.cli.jump_rope import main
from sport_vision.exercises.situp_counter import Landmark


def _pose(lift=0):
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


def _poses(_, timestamp):
    lift = 20 if 1040 <= timestamp <= 1100 or 1240 <= timestamp <= 1300 else 0
    return [_pose(lift)]


_REGULAR_SEGMENTS = {
    1040: ((207, 225), (196, 250)),
    1060: ((146, 253), (174, 253)),
    1080: ((113, 227), (123, 251)),
}


def _clip(segments=None):
    if segments is None:
        segments = _REGULAR_SEGMENTS
    for timestamp in range(0, 1441, 20):
        frame = np.full((300, 320, 3), 135, dtype=np.uint8)
        if timestamp in segments:
            cv2.line(frame, *segments[timestamp], (0, 225, 0), 2)
        yield timestamp / 1000, frame


def _write_clip(path):
    with av.open(str(path), "w") as output:
        stream = output.add_stream("ffv1", rate=50)
        stream.width, stream.height, stream.pix_fmt = 320, 300, "bgr0"
        for _, image in _clip():
            frame = av.VideoFrame.from_ndarray(image, format="bgr24")
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)


class JumpRopeReplayTests(unittest.TestCase):
    def test_replay_fuses_actual_pixels_and_pose_on_the_source_timeline(self):
        result = analyze_frames(
            _clip(), _poses, start_video_ms=1000, duration_ms=400, facing="right"
        )
        self.assertEqual(result.frames, 20)
        self.assertEqual(result.pose_frames, 20)
        self.assertEqual(result.start_video_ms, 1000)
        self.assertEqual(result.observed_until_ms, 380)
        self.assertEqual(result.max_frame_gap_ms, 20)
        self.assertEqual(result.result.count, 1)
        self.assertEqual(result.result.candidate_count, 2)
        self.assertEqual(result.result.review_count, 1)
        confirmed, review = result.result.events
        self.assertEqual(confirmed.passage_ms, 60)
        self.assertEqual(review.reason, "未看到绳子过脚")
        self.assertEqual(result.rope_passages[0].behind_ms, 80)

    def test_rope_track_uses_the_frames_immediately_before_start(self):
        def poses(_, timestamp):
            return [_pose(20 if 1020 <= timestamp <= 1080 else 0)]

        segments = {
            time - 60 if time == 1040 else time - 40: line
            for time, line in _REGULAR_SEGMENTS.items()
        }
        result = analyze_frames(
            _clip(segments), poses, start_video_ms=1000, duration_ms=400, facing="right"
        )

        self.assertEqual(result.result.count, 1)
        self.assertEqual(result.rope_passages[0].front_ms, -20)
        self.assertEqual(result.result.events[0].passage_ms, 20)

    def test_cli_rejects_time_outside_millisecond_range(self):
        with redirect_stderr(StringIO()) as error, self.assertRaises(SystemExit) as context:
            main(["录像.mp4", "--facing", "right", "--start", "1e308"])
        self.assertEqual(context.exception.code, 2)
        self.assertIn("录像开测时间", error.getvalue())

    def test_second_person_breaks_the_current_passage(self):
        def poses(frame, timestamp):
            if timestamp == 1060:
                return [_pose(20), _pose()]
            return _poses(frame, timestamp)

        result = analyze_frames(
            _clip(), poses, start_video_ms=1000, duration_ms=400, facing="right"
        )

        self.assertEqual(result.result.count, 0)
        self.assertEqual(result.pose_frames, 19)
        self.assertIn("跳绳时人体关键点不可用", result.result.review_reasons)
        self.assertEqual(result.rope_passages, ())
        (gap,) = result.observation_gaps
        self.assertEqual((gap.start_ms, gap.end_ms), (60, 80))

    def test_gapped_and_short_capture_requests_review(self):
        frames = (
            (time, frame) for time, frame in _clip() if time <= 1.16 and not 1.04 <= time <= 1.10
        )
        result = analyze_frames(
            frames, _poses, start_video_ms=1000, duration_ms=400, facing="right"
        )

        self.assertEqual(result.max_frame_gap_ms, 100)
        self.assertIn("过绳画面间隔过长", result.result.review_reasons)
        self.assertIn("录像计分画面提前结束", result.result.review_reasons)
        self.assertEqual(
            [(gap.start_ms, gap.end_ms) for gap in result.observation_gaps], [(20, 120), (160, 400)]
        )
        self.assertEqual(result.result.count, 0)

    def test_cli_decodes_and_exports_without_overwriting(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source, model, report = root / "素材.mkv", root / "模型.task", root / "报告.json"
            _write_clip(source)
            model.touch()
            arguments = [
                str(source),
                "--model",
                str(model),
                "--facing",
                "right",
                "--duration",
                "0.4",
                "--report",
                str(report),
            ]
            output = StringIO()
            with (
                patch(
                    "sport_vision.application.jump_rope.create_detector",
                    return_value=nullcontext(None),
                ) as create_detector,
                patch(
                    "sport_vision.application.jump_rope.detect_poses",
                    side_effect=lambda _, frame, timestamp: _poses(frame, timestamp),
                ),
                redirect_stdout(output),
            ):
                self.assertEqual(main(arguments), 0)
            create_detector.assert_called_once_with(model, num_poses=2)
            self.assertIn("确认过绳 1 次", output.getvalue())
            self.assertIn("录像 1.", output.getvalue())
            saved = report.read_text(encoding="utf-8")
            payload = json.loads(saved)
            self.assertEqual(payload["video"], str(source.resolve()))
            self.assertEqual(payload["result"]["count"], 1)
            self.assertEqual(payload["rope_passages"][0]["under_ms"], 60)
            with redirect_stderr(StringIO()) as error, self.assertRaises(SystemExit) as context:
                main(arguments)
            self.assertEqual(context.exception.code, 2)
            self.assertIn("报告文件已存在", error.getvalue())
            self.assertEqual(report.read_text(encoding="utf-8"), saved)
