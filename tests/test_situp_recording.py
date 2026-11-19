"""Verify the saved review retains the final captured score and its timing."""

from pathlib import Path
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from sport_vision.media.situp_recording import AttemptVideo


class FakeWriter:
    def __init__(self, opened=True):
        self.opened = opened
        self.frames = []
        self.releases = 0
        self.fail_write = False

    def isOpened(self):
        return self.opened

    def write(self, frame):
        if self.fail_write:
            raise cv2.error("Encoder write failed")
        self.frames.append(frame.copy())

    def release(self):
        self.releases += 1


def frame(score):
    return np.full((8, 8, 3), score, dtype=np.uint8)


class AttemptVideoTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.writers = []
        self.encoder_opened = True

        def make_writer(*args):
            writer = FakeWriter(self.encoder_opened)
            self.writers.append(writer)
            return writer

        self.enterContext(
            patch("sport_vision.media.situp_recording.cv2.VideoWriter", side_effect=make_writer)
        )
        # These tests inspect the resampler's frames in memory; file decoding
        # is covered independently with the real encoder below.
        self.enterContext(patch.object(AttemptVideo, "_validate_video"))
        self.enterContext(patch("builtins.print"))

    def test_finish_preserves_latest_score_between_output_slots(self):
        recording = AttemptVideo(self.directory)
        recording.write(frame(0), 10)
        recording.write(frame(1), 10.08)
        recording.finish()
        writer = self.writers[0]
        self.assertEqual([int(saved[0, 0, 0]) for saved in writer.frames], [0, 0, 1])
        # The final captured instant lands within one output interval.
        self.assertLess(abs((len(writer.frames) - 1) / recording.FPS - 0.08), 1 / recording.FPS)
        recording.finish()
        self.assertEqual(len(writer.frames), 3)
        self.assertEqual(writer.releases, 1)

    def test_regular_high_rate_input_keeps_duration_and_final_capture(self):
        recording = AttemptVideo(self.directory)
        for index in range(61):
            recording.write(frame(index), 100 + index / 60)
        recording.finish()
        saved = self.writers[0].frames
        self.assertEqual(len(saved), recording.FPS + 1)
        self.assertEqual(int(saved[-1][0, 0, 0]), 60)
        self.assertEqual(sum(int(item[0, 0, 0]) == 60 for item in saved), 1)

    def test_first_frame_and_separate_attempts_do_not_duplicate_or_mix(self):
        recording = AttemptVideo(self.directory)
        recording.finish()
        self.assertFalse(self.writers)
        recording.write(frame(1), 20)
        recording.finish()
        recording.write(frame(2), 100)
        recording.write(frame(3), 100.01)
        recording.finish()
        self.assertEqual([len(writer.frames) for writer in self.writers], [1, 2])
        self.assertEqual(int(self.writers[1].frames[-1][0, 0, 0]), 3)
        self.assertEqual([writer.releases for writer in self.writers], [1, 1])
        self.assertEqual(len(list(self.directory.glob("*.mp4"))), 2)

    def test_stall_does_not_extend_a_frozen_frame_indefinitely(self):
        recording = AttemptVideo(self.directory)
        recording.write(frame(1), 0)
        recording.write(frame(2), 30)
        recording.finish()
        self.assertLessEqual(len(self.writers[0].frames), 13)
        self.assertEqual(int(self.writers[0].frames[-1][0, 0, 0]), 2)

    def test_bad_frame_stops_only_this_attempt_and_finish_allows_next(self):
        recording = AttemptVideo(self.directory)
        recording.write(frame(1), 0)
        recording.write(np.zeros((10, 10, 3), dtype=np.uint8), 0.1)
        recording.write(frame(2), 0.2)
        self.assertEqual(len(self.writers), 1)
        self.assertEqual(self.writers[0].releases, 1)
        recording.finish()
        recording.write(frame(3), 1)
        recording.finish()
        self.assertEqual(len(self.writers), 2)
        self.assertEqual(int(self.writers[1].frames[-1][0, 0, 0]), 3)

    def test_failed_encoder_removes_empty_file_and_can_retry_next_attempt(self):
        recording = AttemptVideo(self.directory)
        self.encoder_opened = False
        recording.write(frame(1), 0)
        self.assertFalse(list(self.directory.glob("*.mp4")))
        recording.finish()
        self.encoder_opened = True
        recording.write(frame(2), 1)
        recording.finish()
        self.assertEqual(len(list(self.directory.glob("*.mp4"))), 1)
        self.assertEqual([writer.releases for writer in self.writers], [1, 1])

    def test_final_flush_failure_releases_encoder_and_allows_next_attempt(self):
        recording = AttemptVideo(self.directory)
        recording.write(frame(1), 0)
        recording.write(frame(2), 0.01)
        self.writers[0].fail_write = True
        recording.finish()
        self.assertEqual(self.writers[0].releases, 1)
        recording.write(frame(3), 1)
        recording.finish()
        self.assertEqual(len(self.writers), 2)
        self.assertEqual(int(self.writers[1].frames[-1][0, 0, 0]), 3)

    def test_failure_survives_repeated_finish_until_first_frame_of_next_attempt(self):
        recording = AttemptVideo(self.directory)
        self.encoder_opened = False
        recording.write(frame(1), 0)
        error = recording.error
        failed_path = recording.last_path
        self.assertTrue(error)
        self.assertIsNone(recording.last_saved_path)
        recording.finish()
        recording.finish()
        self.assertEqual(recording.error, error)
        self.assertEqual(recording.last_path, failed_path)
        self.encoder_opened = True
        recording.write(frame(2), 1)
        self.assertEqual(recording.error, "")
        self.assertNotEqual(recording.last_path, failed_path)
        recording.finish()
        self.assertEqual(recording.last_saved_path, recording.last_path)

    def test_release_error_is_visible_and_does_not_claim_saved(self):
        recording = AttemptVideo(self.directory)
        recording.write(frame(1), 0)
        with patch.object(self.writers[0], "release", side_effect=cv2.error("release failed")):
            recording.finish()
        self.assertIn("release failed", recording.error)
        self.assertIsNone(recording.last_saved_path)


class RecordingFileTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))

    def test_real_mp4_is_decodable_and_retains_latest_capture(self):
        recording = AttemptVideo(self.directory)
        for index in range(11):
            recording.write(np.full((64, 64, 3), index * 20, dtype=np.uint8), index / 20)
        recording.finish()
        self.assertEqual(recording.error, "")
        self.assertEqual(recording.last_saved_path, recording.last_path)
        capture = cv2.VideoCapture(str(recording.last_saved_path))
        try:
            decoded = []
            while True:
                ok, saved = capture.read()
                if not ok:
                    break
                decoded.append(saved)
            self.assertEqual(len(decoded), 11)
            self.assertGreater(float(decoded[-1].mean()), 190)
        finally:
            capture.release()
        recording.finish()
        self.assertTrue(recording.last_saved_path.is_file())

    def test_silent_encoder_failure_never_reports_saved_and_removes_empty_file(self):
        stdout, stderr = StringIO(), StringIO()
        writer = FakeWriter()
        with (
            patch("sport_vision.media.situp_recording.cv2.VideoWriter", return_value=writer),
            redirect_stdout(stdout),
            redirect_stderr(stderr),
        ):
            recording = AttemptVideo(self.directory)
            recording.write(frame(1), 0)
            recording.finish()
        self.assertIn("为空", recording.error)
        self.assertNotIn("Recording saved", stdout.getvalue())
        self.assertIsNone(recording.last_saved_path)
        self.assertFalse(recording.last_path.exists())
        previous_error = recording.error
        recording.finish()
        self.assertEqual(recording.error, previous_error)

    def test_nonempty_corrupt_mp4_is_not_a_saved_recording(self):
        writer = FakeWriter()
        stdout, stderr = StringIO(), StringIO()
        with (
            patch("sport_vision.media.situp_recording.cv2.VideoWriter", return_value=writer),
            redirect_stdout(stdout),
            redirect_stderr(stderr),
        ):
            recording = AttemptVideo(self.directory)
            recording.write(frame(1), 0)
            recording.last_path.write_bytes(b"invalid MP4 data")
            recording.finish()
        self.assertTrue(recording.error)
        self.assertIsNone(recording.last_saved_path)
        self.assertNotIn("Recording saved", stdout.getvalue())
        self.assertTrue(recording.last_path.exists())


if __name__ == "__main__":
    unittest.main()
