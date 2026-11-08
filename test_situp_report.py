"""Review reports preserve times, distinct failure causes and existing files."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from situp_counter import CountResult
from situp_report import SitUpReport


class SitUpReportTests(unittest.TestCase):
    def test_normal_phases_and_top_hold_are_not_reported_as_failures(self):
        report = SitUpReport("side-view.mp4")
        for timestamp, count, phase in (
            (0, 0, "Lie flat on the mat"),
            (80, 0, "Confirming down"),
            (160, 0, "Ready - sit up"),
            (240, 0, "Bring elbows to knees"),
            (320, 0, "Confirming up"),
            (400, 1, "Counted - lower again"),
            (480, 1, "Lie flat on the mat"),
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
            (100, "Keep hands by your head"),
            (200, "Keep hands by your head"),
            (300, "Lie flat on the mat"),
            (400, "Keep hands by your head"),
        ):
            report.observe(timestamp, CountResult(0, phase), people=1)
        self.assertEqual(report.to_dict()["review_intervals"], [
            {"reason": "Keep hands by your head", "start_seconds": 0.1, "end_seconds": 0.2, "frames": 2},
            {"reason": "Keep hands by your head", "start_seconds": 0.4, "end_seconds": 0.4, "frames": 1},
        ])

    def test_multiple_people_not_misclassified_as_missing_landmarks(self):
        report = SitUpReport("test.mp4")
        report.observe(0, CountResult(0, "Tracking lost", issue="Tracking lost"), people=2)
        report.observe(80, CountResult(0, "Tracking lost", issue="Tracking lost"), people=0)
        data = report.to_dict()
        self.assertEqual(data["status"], "needs_review")
        self.assertEqual(data["summary"]["multiple_people_frames"], 1)
        self.assertEqual(data["summary"]["tracking_lost_frames"], 1)
        self.assertEqual([span["reason"] for span in data["review_intervals"]], [
            "Multiple people detected", "Required pose landmarks unavailable",
        ])

    def test_gap_and_missing_landmarks_remain_distinct_without_duplicate_tracking_cue(self):
        report = SitUpReport("test.mp4")
        report.observe(0, CountResult(0, "Tracking lost", issue="Tracking lost"), people=0)
        report.observe(500, CountResult(0, "Tracking lost", issue="Frame gap"), people=0)
        report.observe(1000, CountResult(0, "Tracking lost", issue="Frame gap"), people=2)
        data = report.to_dict()
        self.assertEqual(data["summary"]["tracking_lost_frames"], 2)
        self.assertEqual(data["summary"]["multiple_people_frames"], 1)
        self.assertEqual(data["summary"]["frame_gap_events"], 2)
        intervals = data["review_intervals"]
        self.assertEqual(len(intervals), 3)
        self.assertEqual({span["reason"] for span in intervals}, {
            "Required pose landmarks unavailable", "Frame gap", "Multiple people detected",
        })
        self.assertEqual(intervals[0]["frames"], 2)

    def test_frame_gap_can_overlap_form_cue_and_preserves_count(self):
        report = SitUpReport("test.mp4")
        report.observe(0, CountResult(1, "Counted - lower again"), people=1)
        result = SimpleNamespace(count=1, phase="Keep knees bent", issue="Frame gap")
        report.observe(500, result, people=1)
        data = report.to_dict(stopped_early=True)
        self.assertEqual(data["status"], "stopped_early")
        self.assertTrue(data["needs_review"])
        self.assertEqual(data["summary"]["count"], 1)
        self.assertEqual(data["summary"]["frame_gap_events"], 1)
        self.assertEqual({span["reason"] for span in data["review_intervals"]}, {"Frame gap", "Keep knees bent"})

    def test_invalid_or_repeated_samples_do_not_change_report(self):
        report = SitUpReport("test.mp4")
        report.observe(80, CountResult(1, "Counted - lower again"), people=1)
        before = report.to_dict()
        for timestamp, count, people in ((80, 1, 1), (40, 1, 1), (160, 0, 1), (160, 1, -1)):
            with self.subTest(timestamp=timestamp, count=count, people=people):
                with self.assertRaises(ValueError):
                    report.observe(timestamp, CountResult(count, "Tracking lost"), people=people)
                self.assertEqual(report.to_dict(), before)

    def test_json_round_trip_and_no_overwrite(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "reports" / "situp.json"
            report = SitUpReport("仰卧起坐.mp4")
            report.observe(0, CountResult(0, "Keep knees bent"), people=1)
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
        report.observe(0, CountResult(1, "Counted - lower again"), people=1)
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

            with patch("situp_report.json.dump", side_effect=disk_full):
                with self.assertRaisesRegex(OSError, "No space"):
                    report.save(path)
            self.assertFalse(path.exists())
            report.save(path)
            self.assertEqual(json.loads(path.read_text()), report.to_dict())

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
