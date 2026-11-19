"""验证实时素材生产不受消费者或模型完成速度控制。"""

from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from types import SimpleNamespace
import unittest

import numpy as np

from sport_vision.camera.playlist_feed import VideoPlaylistFeed
from tests.helpers.videos import make_video


class _ObservedFeed(VideoPlaylistFeed):
    def __init__(self, *args, **kwargs):
        self.frames = []
        self._latest = None
        super().__init__(*args, **kwargs)

    @property
    def latest(self):
        return self._latest

    @latest.setter
    def latest(self, value):
        self._latest = value
        if value is not None:
            self.frames.append(value)


class PlaylistFeedTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.first = self.directory / "first.mp4"
        self.second = self.directory / "second.mp4"
        make_video(self.first)
        make_video(self.second)

    def wait_for(self, predicate, seconds=5):
        until = monotonic() + seconds
        while monotonic() < until:
            if predicate():
                return
            sleep(0.005)
        self.fail("实时素材源未在预期时间内推进")

    def test_realtime_playlist_order_stable_identity_and_monotonic_capture_clock(self):
        import av

        opened = []

        def open_video(path):
            opened.append(path)
            return av.open(path)

        feed = _ObservedFeed([self.first, self.second], open_video=open_video)
        started = monotonic()
        with feed:
            self.wait_for(lambda: feed.stats["loops"] >= 2)
            self.assertTrue(feed.is_alive)
            self.assertGreater(monotonic() - started, 2.3)
            self.assertLess(monotonic() - started, 4)
            self.assertGreater(feed.receive_fps, 30)
            state = feed.stats
            self.assertEqual(state["video_count"], 2)
            self.assertEqual(state["source_fps"], 50)
        self.assertFalse(feed.is_alive)
        self.assertEqual(feed.error, "")
        self.assertEqual(opened[:4], [str(self.first), str(self.second)] * 2)
        self.assertEqual(len({frame.stream_id for frame in feed.frames}), 1)
        times = [frame[0] for frame in feed.frames]
        self.assertEqual(times, sorted(set(times)))
        sequences = [frame.sequence for frame in feed.frames]
        self.assertEqual(sequences, sorted(set(sequences)))
        self.assertTrue(all(frame.source_pts is not None for frame in feed.frames))
        self.assertTrue(all(frame.time_base > 0 for frame in feed.frames))
        state["videos"].clear()
        self.assertEqual(len(feed.stats["videos"]), 2)

    def test_source_keeps_advancing_when_consumer_does_not_read(self):
        with VideoPlaylistFeed([self.first]) as feed:
            self.wait_for(lambda: feed.latest is not None)
            early = feed.latest.sequence
            # 模拟模型被阻塞：不读取、不提交、不确认任何一帧。
            sleep(0.3)
            self.assertGreaterEqual(feed.latest.sequence - early, 10)
            self.assertLess(monotonic() - feed.latest[0], 0.1)
            self.assertGreaterEqual(feed.stats["source_emitted"], 10)

    def test_slow_decoder_skips_late_frames_without_delaying_playlist_clock(self):
        clock = SimpleNamespace(now=100.0)
        frame_values = []

        class Frame:
            time_base = Fraction(1, 50)
            is_corrupt = False

            def __init__(self, index):
                self.pts = index

            def to_ndarray(self, format):
                frame_values.append(self.pts)
                return np.full((20, 30, 3), self.pts, np.uint8)

        class Input:
            streams = SimpleNamespace(
                video=[
                    SimpleNamespace(
                        codec_context=SimpleNamespace(thread_count=0),
                        average_rate=50,
                        time_base=Fraction(1, 50),
                    )
                ]
            )

            def __enter__(self):
                return self

            def __exit__(self, *args):
                feed._stop.set()

            def decode(self, **kwargs):
                for index in range(10):
                    if index == 1:
                        clock.now += 0.12
                    yield Frame(index)

        feed = _ObservedFeed([self.first], clock=lambda: clock.now, open_video=lambda _: Input())

        def wait(seconds):
            clock.now += seconds
            return False

        feed._wait = wait
        feed._run()
        self.assertGreater(feed.stats["source_skipped"], 0)
        self.assertLess(len(frame_values), 10)
        self.assertAlmostEqual(feed.frames[-1][0], 100.18)
        self.assertAlmostEqual(feed._next_clip_at, 100.2)
        self.assertEqual(feed.frames[0].sequence, 1)
        self.assertEqual(feed.frames[-1].sequence, 10)
        self.assertEqual(feed.error, "")

    def test_all_bad_sources_report_error_and_stop_without_busy_retry(self):
        broken = self.directory / "broken.mp4"
        broken.write_bytes(b"not-a-video")
        feed = VideoPlaylistFeed([broken])
        with self.assertLogs("sport_vision.client", level="WARNING"):
            with feed:
                self.wait_for(lambda: bool(feed.error))
        self.assertFalse(feed.is_alive)
        self.assertIn("没有可用画面", feed.error)
        self.assertEqual(feed.stats["source_emitted"], 0)

    def test_missing_file_is_skipped_and_valid_next_video_still_runs(self):
        feed = VideoPlaylistFeed([self.directory / "missing.mp4", self.second])
        with self.assertLogs("sport_vision.client", level="WARNING"):
            with feed:
                self.wait_for(lambda: feed.latest is not None)
                self.assertEqual(feed.stats["video_index"], 2)
                self.assertEqual(feed.error, "")
                self.assertTrue(feed.stats["last_source_error"])

    def test_network_inputs_and_empty_playlist_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "至少选择"):
            VideoPlaylistFeed([])
        for value in ("rtsp://user:private@192.0.2.1/live", "https://example.test/video"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "本地录像"):
                VideoPlaylistFeed([value])
