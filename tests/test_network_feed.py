"""One input connection supplies exact frame times and independent recordings."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic, sleep
import unittest
from unittest.mock import patch

import av
import numpy as np

from sport_vision.camera.camera_feed import CameraFeed
from sport_vision.camera.network_feed import (
    _decoder,
    read_network,
)
from sport_vision.application.situp_camera import CameraAttempt
from sport_vision.media.stream_recording import SharedStreamRecording
from tests.helpers.poses import core
from tests.helpers.videos import decoded, make_video


class ObservedFeed(CameraFeed):
    def __init__(self):
        self.frames = []
        self._latest = None
        super().__init__("rtsp://192.0.2.1/video")

    @property
    def latest(self):
        return self._latest

    @latest.setter
    def latest(self, value):
        self._latest = value
        if value is not None:
            self.frames.append(value)


def make_static_video(path, *, frame_count=16, max_b_frames=2):
    with av.open(str(path), "w") as output:
        stream = output.add_stream("libx264", rate=50)
        stream.width, stream.height, stream.pix_fmt = 160, 96, "yuv420p"
        stream.codec_context.max_b_frames = max_b_frames
        for _ in range(frame_count):
            frame = av.VideoFrame.from_ndarray(np.full((96, 160, 3), 120, np.uint8), format="bgr24")
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)


class NetworkFeedTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.source = self.directory / "source.mp4"
        make_video(self.source)

    def test_b_frames_including_decoder_flush_have_exact_source_metadata(self):
        feed = ObservedFeed()
        read_network(feed, self.source)
        with av.open(str(self.source)) as incoming:
            expected = [(frame.pts, frame.time_base) for frame in incoming.decode(video=0)]
        actual = [(frame.source_pts, frame.time_base) for frame in feed.frames]
        self.assertEqual(actual, expected)
        self.assertEqual(len(actual), 32)
        self.assertEqual([frame.sequence for frame in feed.frames], list(range(1, 33)))
        self.assertEqual({frame.stream_id for frame in feed.frames}, {feed.stream_info.token})
        initial = feed.frames[0]
        for frame in feed.frames:
            delta = float(
                frame.source_pts * frame.time_base - initial.source_pts * initial.time_base
            )
            self.assertAlmostEqual(frame[0] - initial[0], delta, places=7)
            self.assertIsInstance(frame.received_at, float)

    def test_identical_pixels_still_publish_every_new_source_timestamp(self):
        static = self.directory / "static.mp4"
        make_static_video(static)
        feed = ObservedFeed()
        read_network(feed, static)
        self.assertEqual(len(feed.frames), 16)
        self.assertEqual(len({frame.source_pts for frame in feed.frames}), 16)
        self.assertTrue(all(np.array_equal(feed.frames[0][1], frame[1]) for frame in feed.frames))

    def test_measured_receive_rate_counts_decoded_frames_without_gui_polling(self):
        source = self.directory / "measured.mp4"
        make_static_video(source, frame_count=64)
        feed = ObservedFeed()
        read_network(feed, source, realtime=True)
        self.assertEqual(len(feed.frames), 64)
        self.assertTrue(40 < feed.receive_fps < 60, feed.receive_fps)

    def test_decode_downscale_keeps_native_metadata_and_every_source_timestamp(self):
        feed = ObservedFeed()
        feed.decode_max_side = 80
        read_network(feed, self.source)
        with av.open(str(self.source)) as source:
            expected = [(frame.pts, frame.time_base) for frame in source.decode(video=0)]
            native_width = source.streams.video[0].width
        self.assertEqual([(frame.source_pts, frame.time_base) for frame in feed.frames], expected)
        self.assertEqual(feed.stream_info.width, native_width)
        self.assertTrue(all(max(frame[1].shape[:2]) <= 80 for frame in feed.frames))

    def test_hardware_decoder_initialization_failure_falls_back_explicitly(self):
        from types import SimpleNamespace
        from unittest.mock import Mock

        feed = ObservedFeed()
        feed.hardware_decode = True
        context = SimpleNamespace()
        stream = SimpleNamespace(codec_context=SimpleNamespace(name="hevc", extradata=b"test"))
        fake_av = SimpleNamespace(
            CodecContext=SimpleNamespace(
                create=Mock(side_effect=[RuntimeError("无显卡解码"), context])
            )
        )
        with (
            patch("sport_vision.camera.network_feed.av", fake_av),
            self.assertLogs("sport_vision.client", level="WARNING"),
        ):
            self.assertIs(_decoder(feed, stream), context)
        self.assertTrue(feed._hardware_decode_failed)
        self.assertEqual(feed.decoder_backend, "software_decode")
        self.assertEqual(context.thread_count, 2)

    def test_rtsp_waits_for_timed_keyframe_but_rejects_later_missing_timestamps(self):
        for network, insert_at in ((True, 0), (True, 2), (False, 0)):
            with self.subTest(network=network, insert_at=insert_at):
                feed = ObservedFeed()
                original_open = av.open
                incoming = av.open(str(self.source))

                class UntimedPacket:
                    streams = incoming.streams

                    def demux(self, stream):
                        for index, packet in enumerate(incoming.demux(stream)):
                            if index == insert_at:
                                untimed = av.Packet(bytes(packet))
                                untimed.time_base = packet.time_base
                                untimed.is_keyframe = True
                                yield untimed
                            yield packet

                    def close(self):
                        incoming.close()

                input_source = feed._index if network else str(self.source)

                def open_source(source, *args, **kwargs):
                    if source == input_source:
                        return UntimedPacket()
                    return original_open(source, *args, **kwargs)

                with patch("sport_vision.camera.network_feed.av.open", side_effect=open_source):
                    expected = "视频流已断开" if network and insert_at == 0 else "缺少有效时间戳"
                    with self.assertRaisesRegex(RuntimeError, expected):
                        read_network(feed, None if network else self.source)
                if network and insert_at == 0:
                    # A buffered short stream that immediately disconnects
                    # never finishes live-clock synchronization. Its initial
                    # untimed packet was still accepted without hiding the
                    # subsequent disconnection behind a timestamp error.
                    self.assertEqual(feed.frames, [])
                    self.assertIsNotNone(feed.stream_info)

    def test_forward_pts_jump_cannot_publish_an_early_deadline_frame(self):
        feed = ObservedFeed()
        original_open = av.open
        incoming = original_open(str(self.source))

        class ChangedTimestamps:
            streams = incoming.streams

            def demux(self, stream):
                for index, packet in enumerate(incoming.demux(stream)):
                    if index >= 8 and packet.pts is not None:
                        packet.pts += int(30 / packet.time_base)
                    yield packet

            def close(self):
                incoming.close()

        def open_source(source, *args, **kwargs):
            return (
                ChangedTimestamps()
                if source == str(self.source)
                else original_open(source, *args, **kwargs)
            )

        with patch("sport_vision.camera.network_feed.av.open", side_effect=open_source):
            with self.assertRaisesRegex(RuntimeError, "时间戳.*(跳变|回退)"):
                read_network(feed, self.source, realtime=True)
        self.assertTrue(feed.frames)
        self.assertLess(feed.frames[-1][0] - feed.frames[0][0], 0.75)

    def test_rtsp_startup_packet_burst_does_not_block_basic_attempt_readiness(self):
        self.check_rtsp_startup_burst(0.4)

    def test_rtsp_startup_burst_over_jump_limit_is_calibrated_before_validation(self):
        self.check_rtsp_startup_burst(1.2)

    def check_rtsp_startup_burst(self, burst_seconds):
        source = self.directory / "startup-burst.mp4"
        make_static_video(source, frame_count=150, max_b_frames=0)
        feed = ObservedFeed()
        original_open = av.open
        incoming = original_open(str(source))
        started = monotonic()

        class BufferedStartup:
            streams = incoming.streams

            def demux(self, stream):
                first_dts = None
                for packet in incoming.demux(stream):
                    if not packet.size:
                        continue
                    if first_dts is None:
                        first_dts = packet.dts
                    source_seconds = float((packet.dts - first_dts) * packet.time_base)
                    # RTSP probing releases a buffered beginning before live
                    # arrivals; calibration must precede the running guard.
                    due_at = started + max(0, source_seconds - burst_seconds)
                    sleep(max(0, due_at - monotonic()))
                    yield packet
                feed._stop.set()

            def close(self):
                incoming.close()

        def open_source(value, *args, **kwargs):
            return (
                BufferedStartup() if value == feed._index else original_open(value, *args, **kwargs)
            )

        attempt = CameraAttempt(prep_seconds=0, basic_mode=True)
        attempt.start(started)
        with patch("sport_vision.camera.network_feed.av.open", side_effect=open_source):
            read_network(feed)

        self.assertGreater(len(feed.frames), 30)
        first_frame = feed.frames[0]
        for frame in feed.frames:
            self.assertLessEqual(frame[0], frame.received_at + 0.05)
            expected_delta = float((frame.source_pts - first_frame.source_pts) * frame.time_base)
            self.assertAlmostEqual(frame[0] - first_frame[0], expected_delta, places=7)
            # A 50 ms model response must accept a genuinely ready person.
            # The former 400 ms future mapping left every such frame waiting.
            attempt.update([core()], frame[0], frame.received_at + 0.05)
        self.assertEqual(attempt.snapshot(feed.frames[-1].received_at + 0.05).phase, "running")

    def test_rtsp_forward_pts_jump_after_clock_sync_is_still_rejected(self):
        source = self.directory / "clock-jump.mp4"
        make_static_video(source, frame_count=100, max_b_frames=0)
        feed = ObservedFeed()
        original_open = av.open
        incoming = original_open(str(source))
        started = monotonic()

        class JumpAfterWarmup:
            streams = incoming.streams

            def demux(self, stream):
                first_dts = None
                for index, packet in enumerate(incoming.demux(stream)):
                    if not packet.size:
                        continue
                    if first_dts is None:
                        first_dts = packet.dts
                    source_seconds = float((packet.dts - first_dts) * packet.time_base)
                    sleep(max(0, started + max(0, source_seconds - 0.4) - monotonic()))
                    if index >= 60:
                        packet.pts += int(30 / packet.time_base)
                    yield packet

            def close(self):
                incoming.close()

        def open_source(value, *args, **kwargs):
            return (
                JumpAfterWarmup() if value == feed._index else original_open(value, *args, **kwargs)
            )

        with patch("sport_vision.camera.network_feed.av.open", side_effect=open_source):
            with self.assertRaisesRegex(RuntimeError, "时间戳.*跳变"):
                read_network(feed)
        self.assertTrue(feed.frames)
        for frame in feed.frames:
            self.assertLess(float(frame.source_pts * frame.time_base), 1.2)

    def test_synchronized_clock_waits_for_early_packets_and_can_cancel_that_wait(self):
        source = self.directory / "early-packets.mp4"
        make_static_video(source, frame_count=100, max_b_frames=0)
        original_open = av.open

        class TimedFeed(ObservedFeed):
            def __init__(self):
                self.published_at = []
                super().__init__()

            @ObservedFeed.latest.setter
            def latest(self, value):
                ObservedFeed.latest.fset(self, value)
                if value is not None:
                    self.published_at.append(monotonic())

        for cancel_wait in (False, True):
            with self.subTest(cancel_wait=cancel_wait):
                feed = TimedFeed()
                incoming = original_open(str(source))
                started = monotonic()
                cancelled_waits = []

                class EarlyPackets:
                    streams = incoming.streams

                    def demux(self, stream):
                        first_dts = None
                        for index, packet in enumerate(incoming.demux(stream)):
                            if not packet.size:
                                continue
                            if first_dts is None:
                                first_dts = packet.dts
                            seconds = float((packet.dts - first_dts) * packet.time_base)
                            # After synchronization, packets arrive 100 ms
                            # earlier while their original PTS remain intact.
                            due_at = started + seconds - (0.1 if index >= 40 else 0)
                            sleep(max(0, due_at - monotonic()))
                            yield packet
                        sleep(0.15)
                        feed._stop.set()

                    def close(self):
                        incoming.close()

                def open_source(value, *args, **kwargs):
                    return (
                        EarlyPackets()
                        if value == feed._index
                        else original_open(value, *args, **kwargs)
                    )

                actual_wait = feed._stop.wait

                def wait_for_frame(timeout=None):
                    if (
                        cancel_wait
                        and timeout is not None
                        and timeout > 0.005
                        and monotonic() - started >= 0.75
                    ):
                        cancelled_waits.append(timeout)
                        feed._stop.set()
                    return actual_wait(timeout)

                with (
                    patch("sport_vision.camera.network_feed.av.open", side_effect=open_source),
                    patch.object(feed._stop, "wait", side_effect=wait_for_frame),
                ):
                    read_network(feed)

                self.assertGreater(len(feed.frames), 10)
                first = feed.frames[0]
                for frame, published_at in zip(feed.frames, feed.published_at, strict=True):
                    self.assertLessEqual(frame[0], published_at)
                    expected_delta = float((frame.source_pts - first.source_pts) * frame.time_base)
                    self.assertAlmostEqual(frame[0] - first[0], expected_delta, places=7)
                if cancel_wait:
                    self.assertTrue(cancelled_waits)
                    self.assertLess(feed.published_at[-1] - started, 1.0)
                else:
                    self.assertTrue(
                        any(frame[0] - frame.received_at > 0.075 for frame in feed.frames)
                    )

    def test_single_input_keeps_recording_while_inference_consumer_pauses(self):
        feed = ObservedFeed()
        recorder = SharedStreamRecording(self.directory / "recordings", feed)
        recorder.start(monotonic())
        failures = []

        def replay():
            try:
                read_network(feed, self.source, realtime=True)
            except Exception as error:
                failures.append(error)

        reader = Thread(target=replay, daemon=True)
        # This spy sees all PyAV opens, including memory template/output files;
        # only one call is allowed to open the input source.
        with patch("sport_vision.camera.network_feed.av.open", wraps=av.open) as opened:
            reader.start()
            try:
                deadline = monotonic() + 3
                while feed.latest is None and reader.is_alive() and monotonic() < deadline:
                    sleep(0.005)
                self.assertIsNotNone(feed.latest)
                first_sequence = feed.latest.sequence
                # Simulate a blocked model/UI consumer: capture and recording
                # must continue without any write(frame) calls from this loop.
                sleep(0.25)
                self.assertGreater(feed.latest.sequence, first_sequence + 3)
                frame = feed.latest
                recorder.note(frame[0], ["测试中：1次"], frame=frame, count=1)
                reader.join(3)
                self.assertFalse(reader.is_alive())
            finally:
                feed._stop.set()
                reader.join(3)
                recorder.finish()
            input_calls = [
                call
                for call in opened.call_args_list
                if call.args and call.args[0] == str(self.source)
            ]
        self.assertEqual(len(input_calls), 1)
        self.assertEqual(failures, [])
        self.assertEqual(recorder.error, "")
        self.assertEqual(decoded(self.source), decoded(recorder.last_saved_path))
        self.assertEqual(len(feed.frames), 32)
        events = [
            json.loads(line)
            for line in recorder.timeline_path.read_text(encoding="utf-8").splitlines()
        ]
        observation = next(event for event in events if event["type"] == "observation")
        self.assertEqual(observation["stream_id"], frame.stream_id)
        self.assertEqual(observation["source_pts"], frame.source_pts)
        self.assertEqual(observation["time_base"], str(frame.time_base))
        started = next(event for event in events if event["type"] == "started")
        self.assertEqual(
            observation["video_pts_seconds"],
            float((frame.source_pts - started["source_base_dts"]) * frame.time_base),
        )


if __name__ == "__main__":
    unittest.main()
