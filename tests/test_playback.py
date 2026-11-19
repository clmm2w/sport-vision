"""真实 H.264 可变时间戳回放、跳转与逐帧定位。"""

from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import av
import numpy as np

from sport_vision.media.playback import VideoPlayback


def _video(path: Path, timestamps: list[int]) -> None:
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=25)
        stream.width, stream.height = 64, 48
        stream.pix_fmt = "yuv420p"
        stream.time_base = Fraction(1, 1000)
        stream.codec_context.time_base = Fraction(1, 1000)
        stream.options = {"crf": "0", "preset": "ultrafast", "g": "5", "bf": "2"}
        for index, timestamp in enumerate(timestamps):
            image = np.full((48, 64, 3), (index * 13) % 250, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(image, format="bgr24")
            frame.pts = timestamp
            frame.time_base = Fraction(1, 1000)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


class VideoPlaybackTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.directory / "可变帧率录像.mp4"
        self.timestamps = [0, 40, 100, 140, 260, 300, 470, 510, 630, 800, 900, 950]
        _video(self.path, self.timestamps)

    def test_next_frame_preserves_true_pts_and_bgr_frame_shape(self) -> None:
        with VideoPlayback(self.path) as playback:
            self.assertEqual(playback.metadata["width"], 64)
            self.assertEqual(playback.metadata["height"], 48)
            self.assertGreaterEqual(playback.metadata["duration"], 0.95)
            frames = []
            while (result := playback.next_frame()) is not None:
                frames.append(result)
            np.testing.assert_allclose(
                [result[0] for result in frames], np.array(self.timestamps) / 1000, atol=0.001
            )
            self.assertEqual(frames[0][1].shape, (48, 64, 3))
            self.assertIsNone(playback.next_frame())

    def test_seek_returns_frame_visible_at_target_and_keeps_following_frame(self) -> None:
        with VideoPlayback(self.path) as playback:
            self.assertAlmostEqual(playback.seek(0.25)[0], 0.14, places=3)
            self.assertAlmostEqual(playback.next_frame()[0], 0.26, places=3)
            self.assertAlmostEqual(playback.seek(0.63)[0], 0.63, places=3)
            self.assertAlmostEqual(playback.next_frame()[0], 0.8, places=3)
            self.assertAlmostEqual(playback.seek(0.0)[0], 0.0, places=3)

    def test_previous_frame_crosses_cache_and_keyframe_boundaries_without_fps_guess(self) -> None:
        with VideoPlayback(self.path, cache_size=2) as playback:
            playback.seek(0.95)
            previous = []
            while (result := playback.previous_frame()) is not None:
                previous.append(result[0])
            np.testing.assert_allclose(
                previous, np.array(self.timestamps[-2::-1]) / 1000, atol=0.001
            )
            self.assertIsNone(playback.previous_frame())
            self.assertAlmostEqual(playback.next_frame()[0], 0.04, places=3)

    def test_seek_past_end_returns_last_frame_and_negative_seeks_to_start(self) -> None:
        with VideoPlayback(self.path) as playback:
            self.assertAlmostEqual(playback.seek(10)[0], 0.95, places=3)
            self.assertIsNone(playback.next_frame())
            self.assertAlmostEqual(playback.seek(-10)[0], 0, places=3)
            with self.assertRaisesRegex(ValueError, "有限秒数"):
                playback.seek(float("nan"))

    def test_decode_memory_is_bounded_and_close_releases_file(self) -> None:
        playback = VideoPlayback(self.path, cache_size=3)
        while playback.next_frame() is not None:
            self.assertLessEqual(len(playback._cache), 3)
        playback.close()
        playback.close()
        with self.assertRaisesRegex(ValueError, "已经关闭"):
            playback.next_frame()
        self.path.unlink()
        self.assertFalse(self.path.exists())

    def test_nonzero_source_pts_is_normalized_to_video_start(self) -> None:
        path = self.directory / "非零起点.mp4"
        _video(path, [timestamp + 5000 for timestamp in self.timestamps])
        with VideoPlayback(path) as playback:
            self.assertAlmostEqual(playback.next_frame()[0], 0, places=3)
            self.assertAlmostEqual(playback.seek(0.25)[0], 0.14, places=3)
            self.assertAlmostEqual(playback.next_frame()[0], 0.26, places=3)

    def test_invalid_video_reports_chinese_error(self) -> None:
        path = self.directory / "坏录像.mp4"
        path.write_bytes(b"broken")
        with self.assertRaisesRegex(ValueError, "无法打开录像"):
            VideoPlayback(path)
