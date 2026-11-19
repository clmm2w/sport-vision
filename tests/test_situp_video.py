"""Exercise the video CLI and report against actual encoded MP4 frames."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
import stat
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

import sport_vision.cli.situp_demo as situp_demo
from tests.helpers.poses import pose


class SitUpVideoTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.model = self.directory / "model.task"
        self.model.write_text("Detector is mocked; video decoding and counting are real.")

    def video(self, frames: int, *, fps: int = 10) -> Path:
        path = self.directory / "input.mp4"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (240, 200))
        self.assertTrue(writer.isOpened())
        try:
            for index in range(frames):
                writer.write(np.full((200, 240, 3), index * 8, dtype=np.uint8))
        finally:
            writer.release()
        return path

    def cli(self, arguments, poses):
        stdout, stderr = io.StringIO(), io.StringIO()
        detector = MagicMock()
        with (
            patch(
                "sys.argv",
                [
                    "sport_vision.cli.situp_demo.py",
                    *map(str, arguments),
                    "--model",
                    str(self.model),
                ],
            ),
            patch.object(situp_demo, "create_detector", return_value=detector) as create,
            patch.object(situp_demo, "detect_poses", side_effect=poses) as detect,
            patch.object(
                situp_demo.cv2, "imshow", side_effect=AssertionError("Preview must stay closed")
            ),
            patch.object(
                situp_demo.cv2, "waitKey", side_effect=AssertionError("Headless mode must not wait")
            ),
            redirect_stdout(stdout),
            redirect_stderr(stderr),
        ):
            status = situp_demo.main()
        return status, stdout.getvalue(), stderr.getvalue(), create, detect

    def test_headless_cli_reports_real_count_times_and_occlusion_and_exports_video(self):
        observations = [
            [pose()],
            [pose()],
            [pose(up=True)],
            [pose(up=True)],
            [],
            [pose()],
            [pose()],
            [pose(up=True)],
            [pose(up=True)],
            [pose(), pose(up=True)],
            [pose()],
            [pose()],
            [pose(up=True)],
            [pose(up=True)],
        ]
        video = self.video(len(observations))
        report_path = self.directory / "report.json"
        output_path = self.directory / "annotated.mp4"
        status, stdout, stderr, create, detect = self.cli(
            [
                video,
                "--no-preview",
                "--report",
                report_path,
                "--output",
                output_path,
            ],
            observations,
        )
        self.assertEqual((status, stderr), (0, ""))
        self.assertIn("仰卧起坐总数：3次", stdout)
        self.assertEqual(detect.call_count, len(observations))
        create.assert_called_once_with(self.model, num_poses=2)
        if os.name != "nt":  # Windows uses ACLs rather than POSIX owner permission bits.
            self.assertEqual(stat.S_IMODE(output_path.stat().st_mode), 0o600)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertEqual(report["summary"]["count"], 3)
        self.assertEqual(report["summary"]["frames"], len(observations))
        self.assertEqual(report["summary"]["tracking_lost_frames"], 1)
        self.assertEqual(report["summary"]["multiple_people_frames"], 1)
        self.assertEqual(report["summary"]["frame_gap_events"], 0)
        self.assertEqual(report["status"], "needs_review")
        self.assertEqual(
            report["repetitions"],
            [
                {"count": 1, "timestamp_seconds": 0.3},
                {"count": 2, "timestamp_seconds": 0.8},
                {"count": 3, "timestamp_seconds": 1.3},
            ],
        )
        self.assertEqual(
            report["review_intervals"],
            [
                {
                    "reason": "缺少必要的人体关键点",
                    "start_seconds": 0.4,
                    "end_seconds": 0.4,
                    "frames": 1,
                },
                {"reason": "检测到多人", "start_seconds": 0.9, "end_seconds": 0.9, "frames": 1},
            ],
        )
        capture = cv2.VideoCapture(str(output_path))
        try:
            self.assertTrue(capture.isOpened())
            decoded = 0
            while capture.read()[0]:
                decoded += 1
            self.assertEqual(decoded, len(observations))
        finally:
            capture.release()

    def test_slow_video_marks_each_gap_and_does_not_bridge_a_rep(self):
        observations = [[pose()], [pose()], [pose(up=True)], [pose(up=True)]]
        video = self.video(len(observations), fps=2)
        report_path = self.directory / "report.json"
        status, stdout, stderr, _, _ = self.cli(
            [video, "--no-preview", "--report", report_path], observations
        )
        self.assertEqual((status, stderr), (0, ""))
        self.assertIn("3 次画面间隔过长", stdout)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertEqual(report["summary"]["count"], 0)
        self.assertEqual(report["summary"]["frame_gap_events"], 3)
        self.assertEqual(report["repetitions"], [])
        self.assertEqual(
            report["review_intervals"],
            [
                {"reason": "画面间隔过长", "start_seconds": 0.5, "end_seconds": 1.5, "frames": 3},
            ],
        )

    def test_annotated_video_race_does_not_overwrite_a_newly_created_file(self):
        video = self.video(1)
        output = self.directory / "race.mp4"
        original_open = os.open

        def create_rival(path, flags, mode=0o777, **kwargs):
            if Path(path) == output and flags & os.O_EXCL:
                output.write_bytes(b"Concurrent winner")
            return original_open(path, flags, mode, **kwargs)

        with patch("sport_vision.cli.situp_demo.os.open", side_effect=create_rival):
            status, _, _, _, detect = self.cli([video, "--no-preview", "--output", output], [])
        self.assertEqual(status, 1)
        self.assertEqual(output.read_bytes(), b"Concurrent winner")
        detect.assert_not_called()

    def test_cli_refuses_existing_report_without_processing_or_changing_files(self):
        video = self.video(1)
        original_video = video.read_bytes()
        report_path = self.directory / "report.json"
        report_path.write_text("Existing review")
        output_path = self.directory / "annotated.mp4"
        status, _, stderr, create, detect = self.cli(
            [
                video,
                "--no-preview",
                "--report",
                report_path,
                "--output",
                output_path,
            ],
            [],
        )
        self.assertEqual(status, 1)
        self.assertIn("报告已存在", stderr)
        create.assert_not_called()
        detect.assert_not_called()
        self.assertEqual(report_path.read_text(encoding="utf-8"), "Existing review")
        self.assertEqual(video.read_bytes(), original_video)
        self.assertFalse(output_path.exists())

    def test_cli_rejects_report_and_annotated_video_sharing_path(self):
        video = self.video(1)
        output_path = self.directory / "same.mp4"
        status, _, stderr, create, detect = self.cli(
            [
                video,
                "--no-preview",
                "--report",
                output_path,
                "--output",
                output_path,
            ],
            [],
        )
        self.assertEqual(status, 1)
        self.assertIn("路径不能与", stderr)
        self.assertFalse(output_path.exists())
        create.assert_not_called()
        detect.assert_not_called()


if __name__ == "__main__":
    unittest.main()
