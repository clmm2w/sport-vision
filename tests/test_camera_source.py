"""Network cameras share live entry points without persisting credentials."""

import argparse
from contextlib import redirect_stderr
from io import StringIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from sport_vision.camera.camera_source import hikvision_url
from sport_vision.camera.camera_feed import CameraFeed, main as preview_main, reserve_camera
from sport_vision.camera.camera_source import (
    camera_label,
    camera_lock_name,
    open_camera,
    parse_camera_source,
    resolve_camera_source,
    validate_camera_source,
)
from sport_vision.vision.gym_calibration import Calibration
from sport_vision.storage.gym_records import StationRecords
from tests.helpers.cameras import BlockingCapture


URL = "rtsp://admin:secret@192.168.11.81:554/Streaming/Channels/101"
REFERENCE = "env:SPORT_VISION_TEST_CAMERA"


class CameraSourceTests(unittest.TestCase):
    def test_parse_local_network_and_environment_sources(self):
        self.assertEqual(parse_camera_source("0"), 0)
        self.assertEqual(parse_camera_source("2"), 2)
        self.assertEqual(parse_camera_source(URL), URL)
        self.assertEqual(parse_camera_source(REFERENCE), REFERENCE)
        for invalid in (
            "-1",
            "video.mp4",
            "http://camera/",
            "rtsp://",
            "rtsp://camera:99999/a",
            "env:",
            "env:bad-name",
            "rtsp://admin:secret@camera:bad/a",
        ):
            with (
                self.subTest(invalid=invalid),
                self.assertRaises(argparse.ArgumentTypeError) as error,
            ):
                parse_camera_source(invalid)
            self.assertNotIn("secret", str(error.exception))
        for invalid in (True, -1, 1.5, "0"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                validate_camera_source(invalid)

    def test_resolve_environment_and_reject_missing_or_recursive_values(self):
        with patch.dict(os.environ, {REFERENCE[4:]: URL}):
            self.assertEqual(resolve_camera_source(REFERENCE), URL)
            self.assertEqual(camera_lock_name(REFERENCE), camera_lock_name(URL))
        for value in ("", "env:OTHER", "not a stream", "rtsp://admin:secret@camera:bad/a"):
            with (
                patch.dict(os.environ, {REFERENCE[4:]: value}),
                self.assertRaises(ValueError) as error,
            ):
                resolve_camera_source(REFERENCE)
            self.assertNotIn("secret", str(error.exception))

    def test_labels_and_lock_files_do_not_expose_credentials(self):
        self.assertEqual(camera_label(URL), "网络摄像头 192.168.11.81:554")
        lock = camera_lock_name(URL)
        self.assertNotIn("admin", lock)
        self.assertNotIn("secret", lock)
        self.assertEqual(
            lock, camera_lock_name("rtsp://other:different@192.168.11.81/Streaming/Channels/102/")
        )
        self.assertNotEqual(lock, camera_lock_name(URL.replace("/101", "/201")))
        self.assertNotEqual(lock, camera_lock_name(URL.replace(".81", ".82")))

    def test_open_network_camera_uses_ffmpeg_and_bounded_timeouts(self):
        with patch("sport_vision.camera.camera_source.cv2.VideoCapture") as capture:
            open_camera(URL)
            args = capture.call_args.args
            self.assertEqual(args[:2], (URL, cv2.CAP_FFMPEG))
            options = dict(zip(args[2][::2], args[2][1::2]))
            self.assertGreater(options[cv2.CAP_PROP_OPEN_TIMEOUT_MSEC], 0)
            self.assertGreater(options[cv2.CAP_PROP_READ_TIMEOUT_MSEC], 0)
            open_camera(1)
            capture.assert_called_with(1)

    def test_network_backend_exception_does_not_echo_the_url(self):
        with patch(
            "sport_vision.camera.camera_source.cv2.VideoCapture", side_effect=cv2.error(URL)
        ):
            with self.assertRaises(RuntimeError) as error:
                open_camera(URL)
        self.assertNotIn("secret", str(error.exception))

    def test_network_ownership_and_failed_read_cleanup(self):
        with (
            TemporaryDirectory() as directory,
            patch("sport_vision.camera.camera_feed.CAMERA_LOCK_DIRECTORY", Path(directory)),
        ):
            capture = BlockingCapture()

            def read_network(feed):
                capture.read_started.set()
                try:
                    capture.allow_read.wait(3)
                    raise RuntimeError("摄像头已断开，或无法读取画面。")
                finally:
                    capture.released.set()

            feed = CameraFeed(URL)
            try:
                with (
                    patch(
                        "sport_vision.camera.network_feed.read_network", side_effect=read_network
                    ),
                    patch("sport_vision.camera.camera_feed.open_camera") as fallback,
                ):
                    feed.__enter__()
                    self.assertTrue(capture.read_started.wait(2))
                    with self.assertRaisesRegex(ValueError, "占用") as error:
                        with reserve_camera(URL.replace("admin:secret", "other:password")):
                            self.fail("Acquired an already reserved network camera")
                    self.assertNotIn("secret", str(error.exception))
                    capture.allow_read.set()
                    feed._thread.join(timeout=2)
                    self.assertIsNone(feed.latest)
                    self.assertTrue(feed.error)
                    self.assertTrue(capture.released.is_set())
                    fallback.assert_not_called()
                    with reserve_camera(URL):
                        pass
            finally:
                capture.allow_read.set()
                feed.__exit__(None, None, None)

    def test_calibration_roundtrip_keeps_reference_without_resolving_password(self):
        with TemporaryDirectory() as directory, patch.dict(os.environ, {REFERENCE[4:]: URL}):
            path = Path(directory) / "calibration.json"
            calibration = Calibration.fixed_view(REFERENCE, np.zeros((480, 640, 3), np.uint8))
            calibration.save(path)
            self.assertNotIn("secret", path.read_text())
            with patch.dict(os.environ, {}, clear=True):
                restored = Calibration.load(path)
            self.assertEqual(restored.camera_index, REFERENCE)
            self.assertEqual(restored.frame_size, (640, 480))
            calibration.camera_index = URL
            with self.assertRaisesRegex(ValueError, "env:"):
                calibration.save(path)
            self.assertEqual(Calibration.load(path).camera_index, REFERENCE)

    def test_hikvision_credentials_are_percent_encoded_and_channels_are_selectable(self):
        url = hikvision_url("192.168.11.81", "554", "user@domain", "p@ss:#/%", "2", True)
        self.assertEqual(
            url, "rtsp://user%40domain:p%40ss%3A%23%2F%25@192.168.11.81:554/Streaming/Channels/202"
        )
        for host in ("http://camera", "camera/path", "user@camera", "camera:8000", ""):
            with self.subTest(host=host), self.assertRaises(ValueError):
                hikvision_url(host, 554, "admin", "secret")

    def test_check_reports_missing_environment_without_opening_a_window(self):
        output = StringIO()
        with patch.dict(os.environ, {REFERENCE[4:]: ""}), redirect_stderr(output):
            self.assertEqual(preview_main(["--camera", REFERENCE, "--check"]), 1)
        self.assertIn("启动前请将 SPORT_VISION_TEST_CAMERA", output.getvalue())

    def test_live_entry_points_accept_network_sources(self):
        import sport_vision.cli.gym_station as gym_station
        import sport_vision.cli.situp_demo as situp_demo
        from sport_vision.cli.pullup_demo import parse_args

        with TemporaryDirectory() as directory:
            model = Path(directory) / "model.task"
            model.touch()
            args = parse_args(
                ["--camera", REFERENCE, "--model", str(model), "--face-model", str(model)]
            )
            self.assertEqual(args.camera, REFERENCE)
            with (
                patch(
                    "sys.argv",
                    [
                        "sport_vision.cli.situp_demo.py",
                        "--camera",
                        URL,
                        "--model",
                        str(model),
                        "--silent",
                    ],
                ),
                patch("sport_vision.cli.situp_demo.process_camera") as run,
            ):
                self.assertEqual(situp_demo.main(), 0)
                run.assert_called_once_with(URL, model, False, True, review_mode=False)
            with (
                patch(
                    "sys.argv",
                    [
                        "sport_vision.cli.gym_station.py",
                        "--data-dir",
                        directory,
                        "run",
                        "mat-01",
                        "--auto",
                        "--camera",
                        REFERENCE,
                        "--model",
                        str(model),
                        "--silent",
                    ],
                ),
                patch("sport_vision.cli.gym_station.run_station") as run,
            ):
                self.assertEqual(gym_station.main(), 0)
                self.assertEqual(run.call_args.kwargs["auto_camera"], REFERENCE)
            with (
                patch(
                    "sys.argv",
                    [
                        "sport_vision.cli.gym_station.py",
                        "--data-dir",
                        directory,
                        "calibrate",
                        "mat-01",
                        "--camera",
                        REFERENCE,
                    ],
                ),
                patch.dict(os.environ, {REFERENCE[4:]: URL}),
                patch(
                    "sport_vision.camera.camera_feed.CAMERA_LOCK_DIRECTORY",
                    Path(directory) / "locks",
                ),
                patch("sport_vision.cli.gym_station.calibrate") as setup,
            ):
                self.assertEqual(gym_station.main(), 0)
                self.assertEqual(setup.call_args.args[0], REFERENCE)

    def test_station_records_remain_exclusive_and_can_reopen_on_windows(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "attempts.sqlite3"
            with StationRecords(path, "mat-01") as records:
                with self.assertRaisesRegex(ValueError, "占用"):
                    with StationRecords(path, "mat-01"):
                        self.fail("Two processes may not write one station database")
                attempt = records.start("S001")
                records.checkpoint(attempt, 2, 10)
            with StationRecords(path, "mat-01") as records:
                self.assertEqual(
                    records._connection().execute("SELECT count, status FROM attempts").fetchone(),
                    (2, "equipment_interrupted"),
                )


if __name__ == "__main__":
    unittest.main()
