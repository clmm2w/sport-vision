"""Camera journals preserve unstarted attempts without inventing a score."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from uuid import UUID

from sport_vision.exercises.situp_counter import CountResult
from sport_vision.storage.situp_live_result import save_camera_result
from sport_vision.exercises.situp_session import SessionResult


class CameraResultTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory())) / "attempts"
        self.state = SessionResult(
            "finished",
            0,
            CountResult(4, "等待躺下"),
            end_reason="completed",
            elapsed_seconds=60.0,
            test_started=True,
        )

    def save(self, state=None, **kwargs):
        return save_camera_result(
            self.directory,
            self.state if state is None else state,
            feedback="已完成",
            review_mode=kwargs.pop("review_mode", False),
            **kwargs,
        )

    def read(self, path):
        return json.loads(path.read_text(encoding="utf-8"))

    def test_not_ready_has_no_zero_score_or_observed_repetitions(self):
        state = replace(
            self.state,
            result=CountResult(0, "等待躺下"),
            end_reason="not_ready",
            elapsed_seconds=0.0,
            test_started=False,
        )
        for review_mode in (False, True):
            with self.subTest(review_mode=review_mode):
                payload = self.read(self.save(state, review_mode=review_mode))
                self.assertFalse(payload["test_started"])
                self.assertIsNone(payload["score"])
                self.assertIsNone(payload["observed_repetitions"])
                self.assertEqual(payload["end_reason"], "not_ready")

    def test_review_mode_records_observation_without_formal_score(self):
        payload = self.read(self.save(review_mode=True))
        self.assertEqual(payload["mode"], "review")
        self.assertIsNone(payload["score"])
        self.assertEqual(payload["observed_repetitions"], 4)
        self.assertTrue(payload["needs_review"])

    def test_basic_mode_is_distinct_from_strict_results(self):
        payload = self.read(self.save(basic_mode=True))
        self.assertEqual(payload["mode"], "basic")
        self.assertEqual(payload["observed_repetitions"], 4)
        self.assertEqual(payload["score"], 4)

    def test_strict_score_is_independent_of_recording_success(self):
        recording_path = self.directory / "attempt.mp4"
        for video_path, video_error in (
            (recording_path, ""),
            (None, "Video encoder unavailable"),
        ):
            with self.subTest(video_path=video_path):
                payload = self.read(self.save(video_path=video_path, video_error=video_error))
                self.assertEqual(payload["mode"], "strict")
                self.assertEqual(payload["score"], 4)
                self.assertEqual(payload["observed_repetitions"], 4)
                self.assertFalse(payload["needs_review"])
                self.assertEqual(payload["recording_error"], video_error)
                self.assertEqual(
                    payload["recording_path"],
                    None if video_path is None else str(video_path),
                )

    def test_review_reasons_mark_strict_result_and_preserve_details(self):
        state = replace(
            self.state,
            review_reasons=("Camera disconnected",),
            end_reason="equipment_interrupted",
            elapsed_seconds=12.5,
        )
        path = self.save(state)
        payload = self.read(path)
        self.assertEqual(payload["schema_version"], 1)
        self.assertEqual(payload["score"], 4)
        self.assertTrue(payload["needs_review"])
        self.assertEqual(payload["review_reasons"], ["Camera disconnected"])
        self.assertEqual(payload["end_reason"], "equipment_interrupted")
        self.assertEqual(payload["elapsed_seconds"], 12.5)
        self.assertEqual(payload["count_phase"], state.result.phase)
        self.assertEqual(payload["feedback"], "已完成")
        self.assertIn("已完成", path.read_text(encoding="utf-8"))
        self.assertEqual(
            datetime.fromisoformat(payload["recorded_at"]).utcoffset(),
            timedelta(hours=8),
        )
        self.assertEqual(
            set(payload),
            {
                "schema_version",
                "recorded_at",
                "mode",
                "test_started",
                "score",
                "observed_repetitions",
                "needs_review",
                "end_reason",
                "elapsed_seconds",
                "count_phase",
                "feedback",
                "review_reasons",
                "recording_path",
                "recording_error",
            },
        )

    def test_repeated_attempts_get_distinct_files_and_preserve_existing_data(self):
        first = self.save()
        original = first.read_bytes()
        second = self.save(replace(self.state, result=CountResult(2, "等待躺下")))
        self.assertNotEqual(first, second)
        self.assertEqual(first.read_bytes(), original)
        self.assertEqual(self.read(second)["score"], 2)

    def test_name_collision_refuses_to_overwrite(self):
        fixed_now = datetime(2026, 11, 8, 15, 30, tzinfo=timezone(timedelta(hours=8)))
        with patch("sport_vision.storage.situp_live_result.datetime") as clock:
            clock.now.return_value = fixed_now
            with patch("sport_vision.storage.situp_live_result.uuid4", return_value=UUID(int=1)):
                first = self.save()
                original = first.read_bytes()
                with self.assertRaises(FileExistsError):
                    self.save()
                self.assertEqual(first.read_bytes(), original)
        self.assertEqual(list(self.directory.glob("*.tmp")), [])

    def test_write_failure_propagates_without_publishing_partial_json(self):
        with patch(
            "sport_vision.storage.situp_live_result.json.dump", side_effect=OSError("disk full")
        ):
            with self.assertRaisesRegex(OSError, "disk full"):
                self.save()
        self.assertEqual(list(self.directory.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
