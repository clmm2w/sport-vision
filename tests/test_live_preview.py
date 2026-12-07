"""Fresh frames keep flowing while inference or the encoder is slow."""

from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from sport_vision.media.live_preview import LivePreview, render_preview
from sport_vision.exercises.situp_counter import Landmark
from sport_vision.cli.preview import infer_live, select_video_points
from sport_vision.media.situp_recording import AsyncAttemptVideo
from sport_vision.media.video_encoder import VideoEncoder


class LivePreviewTests(unittest.TestCase):
    def test_review_suggestion_stays_on_its_frame_and_requires_a_click(self):
        image = np.zeros((80, 160, 3), np.uint8)
        landing = (1.0, image)
        player = Mock(next_frame=Mock(return_value=(1.04, image)), previous_frame=Mock())
        player.previous_frame.return_value = landing
        keys = iter((13, ord("d"), ord("a"), 13))

        def wait_key(_delay):
            key = next(keys)
            if key == 13 and show.call_count == 4:
                mouse = install_mouse.call_args.args[1]
                mouse(cv2.EVENT_LBUTTONDOWN, 70, 40, 0, None)
            return key

        with (
            patch("cv2.namedWindow"),
            patch("cv2.destroyWindow"),
            patch("cv2.setMouseCallback") as install_mouse,
            patch("cv2.getWindowProperty", return_value=1),
            patch("cv2.imshow") as show,
            patch("cv2.waitKey", side_effect=wait_key),
        ):
            selected = select_video_points(
                "复核", player, landing, ("点击鞋底触地点。",), suggestion=(40.0, 28.0)
            )

        self.assertEqual(show.call_count, 4)
        self.assertIs(selected[0], landing)
        self.assertEqual(selected[1], [(70.0, 40.0)])
        pixels = [tuple(call.args[1][28, 40]) for call in show.call_args_list]
        self.assertEqual(pixels, [(0, 165, 255), (0, 165, 255), (0, 0, 0), (0, 165, 255)])

    def test_preview_scales_landmarks_without_mutating_source_or_coordinates(self):
        raw = np.zeros((1440, 2560, 3), np.uint8)
        points = [Landmark(1280, 720, 0.9)]
        draw = Mock()
        display = render_preview(raw, draw, ["测试中"], points)
        self.assertEqual(display.shape, (720, 1280, 3))
        self.assertEqual(draw.call_args.args[1], [Landmark(640, 360, 0.9)])
        self.assertEqual(points, [Landmark(1280, 720, 0.9)])
        self.assertFalse(raw.any())

    def test_raw_recording_is_not_driven_by_preview_pixel_writes(self):
        raw = np.zeros((1440, 2560, 3), np.uint8)
        recorder = Mock(raw_stream=True)
        camera = SimpleNamespace(latest=(1, raw), error="")
        live = LivePreview(camera, "预览", 0, raw.shape, Mock(), [], recording=recorder)
        with patch("cv2.imshow") as show:
            live.poll()
        recorder.write.assert_not_called()
        self.assertEqual(show.call_args.args[1].shape, (720, 1280, 3))
        self.assertIs(live.frames[-1][1], raw)

    def test_slow_inference_displays_and_records_each_new_frame_without_stale_skeleton(self):
        camera = SimpleNamespace(latest=None, error="")
        recorder, draw = Mock(), Mock()
        live = LivePreview(
            camera, "测试", 0, (64, 64, 3), draw, ["已确认：1"], recording=recorder, deadline=0.09
        )

        def infer(frame, timestamp, poll):
            for index in range(1, 6):
                camera.latest = (index / 50, np.full_like(frame, index))
                poll()
                poll()  # Repeated polling must not duplicate a capture.
            return ["结果"]

        with (
            patch("cv2.waitKey", return_value=-1),
            patch("cv2.getWindowProperty", return_value=1),
            patch("cv2.imshow") as show,
        ):
            result = infer_live(
                SimpleNamespace(infer=infer),
                np.zeros((64, 64, 3), np.uint8),
                0,
                "测试",
                [],
                refresh=live.poll,
            )
        self.assertEqual(result, ["结果"])
        self.assertEqual(show.call_count, 5)
        self.assertEqual(
            [call.args[1] for call in recorder.write.call_args_list], [0.02, 0.04, 0.06, 0.08]
        )
        self.assertTrue(all(call.args[1] is None for call in draw.call_args_list))
        self.assertEqual(len(live.frames), 1)
        self.assertEqual(int(live.display([])[0, 0, 0]), 5)

    def test_disconnect_and_resolution_change_do_not_leak_into_recording(self):
        camera = SimpleNamespace(latest=(1, np.zeros((32, 32, 3), np.uint8)), error="")
        recorder = Mock()
        live = LivePreview(camera, "测试", 0, (64, 64, 3), Mock(), [], recording=recorder)
        with patch("cv2.imshow") as show:
            live.poll()
            camera.latest = (2, np.zeros((64, 64, 3), np.uint8))
            camera.error = "断线"
            live.poll()
        show.assert_not_called()
        recorder.write.assert_not_called()


class AsyncVideoTests(unittest.TestCase):
    def test_hardware_initialization_failure_closes_containers_and_uses_software(self):
        containers = [Mock(), Mock(), Mock()]
        containers[0].start_encoding.side_effect = OSError("硬件不可用")
        containers[1].start_encoding.side_effect = OSError("驱动不可用")
        with patch("sport_vision.media.video_encoder.av.open", side_effect=containers):
            encoder = VideoEncoder("unused.mp4", 50, (2560, 1440))
        self.assertEqual(encoder.backend, "libx264")
        containers[0].close.assert_called_once()
        containers[1].close.assert_called_once()
        containers[2].close.assert_not_called()

    def test_blocked_encoder_does_not_block_producer_and_queue_is_bounded(self):
        entered, release = Event(), Event()
        saved = []

        def write(frame, timestamp, label):
            entered.set()
            release.wait(5)
            saved.append((timestamp, int(frame[0, 0, 0])))

        with TemporaryDirectory() as folder:
            video = AsyncAttemptVideo(Path(folder))
            with (
                patch.object(video._video, "write", side_effect=write),
                patch.object(video._video, "finish") as finish,
            ):
                frame = np.zeros((64, 64, 3), np.uint8)
                try:
                    video.write(frame, 0)
                    self.assertTrue(entered.wait(2))
                    for index in range(1, 100):
                        frame[:] = index
                        video.write(frame, index / 50)
                    frame[:] = 255
                    self.assertLessEqual(len(video._queue), 32)
                    self.assertGreater(video.dropped_frames, 0)
                finally:
                    release.set()
                    video.finish()
                self.assertEqual(saved[0], (0, 0))
                self.assertEqual(saved[-1], (99 / 50, 99))
                self.assertEqual(sorted(saved), saved)
                video.finish()
                finish.assert_called_once()

    def test_real_file_matches_source_fps_and_retains_final_frame_and_restarts(self):
        with TemporaryDirectory() as folder:
            video = AsyncAttemptVideo(Path(folder))
            for fps in (50, 25):
                video.set_fps(fps)
                for index in range(11):
                    video.write(np.full((64, 64, 3), index * 20, np.uint8), index / fps)
                video.finish()
                self.assertEqual(video.error, "")
                capture = cv2.VideoCapture(str(video.last_saved_path))
                try:
                    self.assertEqual(capture.get(cv2.CAP_PROP_FPS), fps)
                    self.assertEqual(capture.get(cv2.CAP_PROP_FRAME_COUNT), 11)
                    capture.set(cv2.CAP_PROP_POS_FRAMES, 10)
                    ok, final = capture.read()
                    self.assertTrue(ok)
                    self.assertGreater(float(final.mean()), 180)
                finally:
                    capture.release()


if __name__ == "__main__":
    unittest.main()
