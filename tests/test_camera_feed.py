"""Exclusive camera ownership survives thread failures and blocked device I/O."""

from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from tests.helpers.cameras import BlockingCapture
from unittest.mock import Mock, patch

import numpy as np

from sport_vision.camera.camera_feed import CameraFeed, reserve_camera


class CameraOwnershipTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.locks = self.directory / "shared-camera-locks"
        self.enterContext(
            patch("sport_vision.camera.camera_feed.CAMERA_LOCK_DIRECTORY", self.locks)
        )

    def assert_reserved(self, index):
        with self.assertRaisesRegex(ValueError, "占用"):
            with reserve_camera(index):
                self.fail("A second owner acquired the camera")

    def child_reservation(self, index, cwd):
        script = """
from pathlib import Path
import sys
import sport_vision.camera.camera_feed as camera_feed
camera_feed.CAMERA_LOCK_DIRECTORY = Path(sys.argv[1])
try:
    with camera_feed.reserve_camera(int(sys.argv[2])):
        print('ACQUIRED')
except ValueError:
    print('BUSY')
"""
        result = subprocess.run(
            [sys.executable, "-c", script, str(self.locks), str(index)],
            cwd=cwd,
            text=True,
            capture_output=True,
            timeout=10,
            check=True,
        )
        return result.stdout.strip()

    def test_same_camera_is_exclusive_across_processes_and_working_directories(self):
        first_data = self.directory / "data-a"
        second_data = self.directory / "data-b"
        first_data.mkdir()
        second_data.mkdir()
        with reserve_camera(0):
            self.assert_reserved(0)
            self.assertEqual(self.child_reservation(0, first_data), "BUSY")
            self.assertEqual(self.child_reservation(0, second_data), "BUSY")
            self.assertEqual(self.child_reservation(1, second_data), "ACQUIRED")
        self.assertEqual(self.child_reservation(0, second_data), "ACQUIRED")

    def test_reservation_exception_releases_lock_without_removing_lock_file(self):
        with self.assertRaisesRegex(RuntimeError, "calibration failed"):
            with reserve_camera(2):
                raise RuntimeError("calibration failed")
        with reserve_camera(2):
            self.assertTrue((self.locks / "camera-2.lock").exists())

    def test_invalid_camera_index_is_rejected(self):
        for index in (-1, True, "0", 1.5):
            with self.subTest(index=index), self.assertRaises(ValueError):
                with reserve_camera(index):
                    pass

    def test_thread_start_failure_releases_reservation(self):
        feed = CameraFeed(0)
        with patch.object(feed._thread, "start", side_effect=RuntimeError("thread failed")):
            with self.assertRaisesRegex(RuntimeError, "thread failed"):
                feed.__enter__()
        with reserve_camera(0):
            pass

    def test_camera_open_failure_releases_after_worker_exits(self):
        capture = BlockingCapture(opened=False)
        feed = CameraFeed(0)
        with patch("sport_vision.camera.camera_feed.cv2.VideoCapture", return_value=capture):
            with feed:
                feed._thread.join(timeout=2)
                self.assertFalse(feed._thread.is_alive())
                self.assertIn("无法打开摄像头", feed.error)
                self.assertTrue(capture.released.is_set())
                with reserve_camera(0):
                    pass

    def test_opt_in_read_grace_recovers_after_initial_and_intermediate_empty_reads(self):
        feed = CameraFeed(0, read_grace=1)
        image = np.zeros((8, 12, 3), dtype=np.uint8)
        other = np.ones_like(image)

        def stop_after_frames():
            yield False, None
            yield True, image
            yield False, None
            feed._stop.set()
            yield True, other

        capture = Mock()
        capture.isOpened.return_value = True
        capture.get.return_value = 30
        capture.read.side_effect = stop_after_frames()
        with patch("sport_vision.camera.camera_feed.open_camera", return_value=capture), feed:
            feed._thread.join(timeout=2)
            self.assertEqual(feed.error, "")
            self.assertEqual(feed.latest.sequence, 2)
        capture.release.assert_called_once()

    def test_network_authentication_failure_stops_retry_and_hides_password(self):
        import av

        source = "rtsp://admin:private-password@192.168.11.81:554/Streaming/Channels/101"
        for error_type, status in (
            (av.error.HTTPUnauthorizedError, "401"),
            (av.error.HTTPForbiddenError, "403"),
        ):
            with self.subTest(status=status):
                feed = CameraFeed(source, retry=True)
                with patch(
                    "sport_vision.camera.network_feed.read_network",
                    side_effect=error_type(1, source),
                ) as read:
                    with feed:
                        feed._thread.join(timeout=2)
                        self.assertFalse(feed._thread.is_alive())
                        self.assertEqual(read.call_count, 1)
                        self.assertIn(status, feed.error)
                        self.assertNotIn("private-password", feed.error)

    def test_camera_constructor_exception_releases_reservation(self):
        feed = CameraFeed(0)
        with patch(
            "sport_vision.camera.camera_feed.cv2.VideoCapture",
            side_effect=RuntimeError("backend failed"),
        ):
            with feed:
                feed._thread.join(timeout=2)
                self.assertEqual(feed.error, "backend failed")
                with reserve_camera(0):
                    pass

    def test_blocked_read_keeps_lock_after_bounded_exit_until_capture_is_released(self):
        capture = BlockingCapture()
        feed = CameraFeed(0)
        try:
            with patch("sport_vision.camera.camera_feed.cv2.VideoCapture", return_value=capture):
                feed.__enter__()
                self.assertTrue(capture.read_started.wait(2))
                self.assert_reserved(0)
                # Simulate the bounded join returning while read() is stuck.
                with patch.object(feed._thread, "join"):
                    feed.__exit__(None, None, None)
                self.assertTrue(feed._thread.is_alive())
                self.assertFalse(capture.released.is_set())
                self.assert_reserved(0)
                capture.allow_read.set()
                feed._thread.join(timeout=2)
                self.assertFalse(feed._thread.is_alive())
                self.assertTrue(capture.released.is_set())
                with reserve_camera(0):
                    pass
        finally:
            capture.allow_read.set()
            feed._thread.join(timeout=2)

    def test_blocked_device_release_keeps_reservation_until_release_returns(self):
        capture = BlockingCapture(block_release=True)
        capture.allow_read.set()
        feed = CameraFeed(0)
        try:
            with patch("sport_vision.camera.camera_feed.cv2.VideoCapture", return_value=capture):
                feed.__enter__()
                self.assertTrue(capture.release_started.wait(2))
                with patch.object(feed._thread, "join"):
                    feed.__exit__(None, None, None)
                self.assert_reserved(0)
                capture.allow_release.set()
                feed._thread.join(timeout=2)
                self.assertFalse(feed._thread.is_alive())
                with reserve_camera(0):
                    pass
        finally:
            capture.allow_release.set()
            feed._thread.join(timeout=2)

    def test_retry_holds_ownership_and_releases_when_stopped(self):
        failed = BlockingCapture(opened=False)
        live = BlockingCapture()
        feed = CameraFeed(0, retry=True)
        try:
            with (
                patch(
                    "sport_vision.camera.camera_feed.cv2.VideoCapture", side_effect=[failed, live]
                ) as open_camera,
                patch.object(feed._stop, "wait", side_effect=lambda timeout: feed._stop.is_set()),
            ):
                feed.__enter__()
                self.assertTrue(live.read_started.wait(2))
                self.assertEqual(open_camera.call_count, 2)
                self.assertTrue(failed.released.is_set())
                self.assert_reserved(0)
                feed._stop.set()
                live.allow_read.set()
                feed.__exit__(None, None, None)
                self.assertTrue(live.released.is_set())
                with reserve_camera(0):
                    pass
        finally:
            live.allow_read.set()
            feed._stop.set()
            feed._thread.join(timeout=2)

    def test_second_feed_is_rejected_before_opening_the_same_camera(self):
        capture = BlockingCapture()
        first = CameraFeed(0)
        second = CameraFeed(0)
        try:
            with patch(
                "sport_vision.camera.camera_feed.cv2.VideoCapture", return_value=capture
            ) as open_camera:
                first.__enter__()
                self.assertTrue(capture.read_started.wait(2))
                with self.assertRaisesRegex(ValueError, "占用"):
                    second.__enter__()
                self.assertEqual(open_camera.call_count, 1)
                capture.allow_read.set()
                first.__exit__(None, None, None)
        finally:
            capture.allow_read.set()
            first._thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
