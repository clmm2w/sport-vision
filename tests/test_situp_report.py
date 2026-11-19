"""Review reports preserve times, distinct failure causes and existing files."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from sport_vision.exercises.situp_counter import CountResult
from sport_vision.storage.situp_report import SitUpReport


class SitUpReportTests(unittest.TestCase):
    def test_normal_phases_and_top_hold_are_not_reported_as_failures(self):
        report = SitUpReport("side-view.mp4")
        for timestamp, count, phase in (
            (0, 0, "请在垫子上躺平"),
            (80, 0, "正在确认躺稳"),
            (160, 0, "已就位，请坐起"),
            (240, 0, "请将双肘靠近膝部"),
            (320, 0, "正在确认坐起"),
            (400, 1, "已计数，请重新躺下"),
            (480, 1, "请在垫子上躺平"),
        ):
            report.observe(timestamp, CountResult(count, phase), people=1)
        data = report.to_dict()
        self.assertEqual(data["status"], "finished")
        self.assertEqual(data["repetitions"], [{"count": 1, "timestamp_seconds": 0.4}])
        self.assertEqual(data["review_intervals"], [])
        self.assertEqual(data["summary"]["frames"], 7)
        self.assertFalse(data["needs_review"])

    def test_contiguous_cues_merge_and_recurrence_has_separate_interval(self):
        report = SitUpReport("test.mp4")
        for timestamp, phase in (
            (100, "请将双手保持在头部旁"),
            (200, "请将双手保持在头部旁"),
            (300, "请在垫子上躺平"),
            (400, "请将双手保持在头部旁"),
        ):
            report.observe(timestamp, CountResult(0, phase), people=1)
        self.assertEqual(
            report.to_dict()["review_intervals"],
            [
                {
                    "reason": "请将双手保持在头部旁",
                    "start_seconds": 0.1,
                    "end_seconds": 0.2,
                    "frames": 2,
                },
                {
                    "reason": "请将双手保持在头部旁",
                    "start_seconds": 0.4,
                    "end_seconds": 0.4,
                    "frames": 1,
                },
            ],
        )

    def test_multiple_people_not_misclassified_as_missing_landmarks(self):
        report = SitUpReport("test.mp4")
        report.observe(
            0, CountResult(0, "关键点不足，跟踪丢失", issue="关键点不足，跟踪丢失"), people=2
        )
        report.observe(
            80, CountResult(0, "关键点不足，跟踪丢失", issue="关键点不足，跟踪丢失"), people=0
        )
        data = report.to_dict()
        self.assertEqual(data["status"], "needs_review")
        self.assertEqual(data["summary"]["multiple_people_frames"], 1)
        self.assertEqual(data["summary"]["tracking_lost_frames"], 1)
        self.assertEqual(
            [span["reason"] for span in data["review_intervals"]],
            [
                "检测到多人",
                "缺少必要的人体关键点",
            ],
        )

    def test_gap_and_missing_landmarks_remain_distinct_without_duplicate_tracking_cue(self):
        report = SitUpReport("test.mp4")
        report.observe(
            0, CountResult(0, "关键点不足，跟踪丢失", issue="关键点不足，跟踪丢失"), people=0
        )
        report.observe(500, CountResult(0, "关键点不足，跟踪丢失", issue="画面间隔过长"), people=0)
        report.observe(1000, CountResult(0, "关键点不足，跟踪丢失", issue="画面间隔过长"), people=2)
        data = report.to_dict()
        self.assertEqual(data["summary"]["tracking_lost_frames"], 2)
        self.assertEqual(data["summary"]["multiple_people_frames"], 1)
        self.assertEqual(data["summary"]["frame_gap_events"], 2)
        intervals = data["review_intervals"]
        self.assertEqual(len(intervals), 3)
        self.assertEqual(
            {span["reason"] for span in intervals},
            {
                "缺少必要的人体关键点",
                "画面间隔过长",
                "检测到多人",
            },
        )
        self.assertEqual(intervals[0]["frames"], 2)

    def test_frame_gap_can_overlap_form_cue_and_preserves_count(self):
        report = SitUpReport("test.mp4")
        report.observe(0, CountResult(1, "已计数，请重新躺下"), people=1)
        result = SimpleNamespace(count=1, phase="请保持屈膝", issue="画面间隔过长")
        report.observe(500, result, people=1)
        data = report.to_dict(stopped_early=True)
        self.assertEqual(data["status"], "stopped_early")
        self.assertTrue(data["needs_review"])
        self.assertEqual(data["summary"]["count"], 1)
        self.assertEqual(data["summary"]["frame_gap_events"], 1)
        self.assertEqual(
            {span["reason"] for span in data["review_intervals"]}, {"画面间隔过长", "请保持屈膝"}
        )

    def test_invalid_or_repeated_samples_do_not_change_report(self):
        report = SitUpReport("test.mp4")
        report.observe(80, CountResult(1, "已计数，请重新躺下"), people=1)
        before = report.to_dict()
        for timestamp, count, people in ((80, 1, 1), (40, 1, 1), (160, 0, 1), (160, 1, -1)):
            with self.subTest(timestamp=timestamp, count=count, people=people):
                with self.assertRaises(ValueError):
                    report.observe(
                        timestamp, CountResult(count, "关键点不足，跟踪丢失"), people=people
                    )
                self.assertEqual(report.to_dict(), before)

    def test_json_round_trip_and_no_overwrite(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "reports" / "situp.json"
            report = SitUpReport("仰卧起坐.mp4")
            report.observe(0, CountResult(0, "请保持屈膝"), people=1)
            report.save(path)
            content = path.read_text(encoding="utf-8")
            self.assertEqual(json.loads(content), report.to_dict())
            self.assertNotIn("landmarks", json.loads(content))
            with self.assertRaises(FileExistsError):
                SitUpReport("new.mp4").save(path)
            self.assertEqual(path.read_text(encoding="utf-8"), content)

    def test_empty_report_is_serializable_and_snapshot_is_detached(self):
        report = SitUpReport("test.mp4")
        self.assertIsNone(report.to_dict()["summary"]["first_timestamp_seconds"])
        report.observe(0, CountResult(1, "已计数，请重新躺下"), people=1)
        snapshot = report.to_dict()
        snapshot["repetitions"][0]["count"] = 99
        self.assertEqual(report.to_dict()["repetitions"][0]["count"], 1)

    def test_report_failure_removes_partial_file_and_allows_retry(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            report = SitUpReport("test.mp4")

            def disk_full(data, stream, **kwargs):
                stream.write('{"partial":')
                raise OSError("No space left on device")

            with patch("sport_vision.storage.situp_report.json.dump", side_effect=disk_full):
                with self.assertRaisesRegex(OSError, "No space"):
                    report.save(path)
            self.assertFalse(path.exists())
            report.save(path)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), report.to_dict())

    @unittest.skipIf(os.name == "nt", "POSIX modes are not Windows ACLs")
    def test_new_report_is_private_even_with_permissive_umask(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            previous = os.umask(0)
            try:
                SitUpReport("test.mp4").save(path)
            finally:
                os.umask(previous)
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)


if __name__ == "__main__":
    unittest.main()
