"""Original video packets survive slow inference, stop and failure handling."""

import json
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep
import unittest
from tests.helpers.videos import make_video, decoded
from unittest.mock import Mock, patch
from types import SimpleNamespace

import av

from sport_vision.media.stream_recording import (
    SharedStreamRecording,
    StreamRecording,
    _record_process,
    camera_recording,
    remux_stream,
)
from sport_vision.media.stream_packets import EncodedPacket, StreamInfo
from sport_vision.media.situp_recording import AsyncAttemptVideo


def stuck_recorder(source, path, stop, connection):
    sleep(60)


class StreamRecordingTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.source = self.folder / "source.mp4"
        make_video(self.source)

    def test_packet_copy_preserves_every_decoded_frame_and_b_frame_order(self):
        destination = self.folder / "original.mp4"
        reports = []
        stats = remux_stream(self.source, destination, Event(), lambda *args: reports.append(args))
        self.assertEqual(stats["packets"], 32)
        self.assertEqual(decoded(self.source), decoded(destination))
        with av.open(str(destination)) as video:
            self.assertEqual(video.streams.video[0].average_rate, 50)
            self.assertEqual(video.streams.video[0].codec_context.name, "h264")
        self.assertEqual(reports[0][0], "started")

    def test_background_recording_needs_no_pixel_writes_and_records_timeline(self):
        recorder = StreamRecording(self.folder, self.source)
        recorder.start(100)
        try:
            recorder.note(100.1, ["测试中：1次"], count=1)
            recorder.note(100.1, ["测试结束：1次"], count=1, final=True)
            recorder._process.join(timeout=10)
        finally:
            recorder.finish()
        self.assertEqual(recorder.error, "")
        self.assertEqual(decoded(self.source), decoded(recorder.last_saved_path))
        events = [
            json.loads(line)
            for line in recorder.timeline_path.read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual(events[0]["alignment"], "receiver_monotonic_approximate")
        self.assertTrue(any(event.get("count") == 1 for event in events))
        self.assertTrue(any(event.get("final") for event in events))
        self.assertTrue(events[-1]["saved"])
        recorder.finish()
        self.assertEqual(len(list(self.folder.glob("*-original.mp4"))), 1)

    def test_no_keyframe_never_claims_a_valid_recording(self):
        stop = Event()
        stop.set()
        with self.assertRaisesRegex(OSError, "关键帧"):
            remux_stream(self.source, self.folder / "empty.mp4", stop, Mock())

    def test_force_stop_is_bounded_and_never_claims_saved(self):
        recorder = StreamRecording(self.folder, self.source, _target=stuck_recorder)
        recorder.STOP_TIMEOUT = 0.05
        recorder.start(100)
        started = monotonic()
        recorder.finish()
        self.assertLess(monotonic() - started, 2)
        self.assertIn("超时", recorder.error)
        self.assertIsNone(recorder.last_saved_path)
        self.assertIsNone(recorder._process)

    def test_native_errors_cannot_expose_camera_credentials(self):
        connection = Mock()
        secret = "rtsp://admin:secret@192.0.2.1/video"
        with patch(
            "sport_vision.media.stream_recording.remux_stream", side_effect=ValueError(secret)
        ):
            _record_process(secret, "unused.mp4", Event(), connection)
        self.assertNotIn("secret", str(connection.send.call_args))
        self.assertEqual(connection.send.call_args.args[0][0], "error")

    def test_opt_in_and_local_fallback(self):
        self.assertIsInstance(camera_recording(None, "env:NOT_SET"), AsyncAttemptVideo)
        self.assertIsInstance(camera_recording(self.folder, 0), AsyncAttemptVideo)
        with self.assertRaisesRegex(ValueError, "共享"):
            camera_recording(self.folder, "rtsp://192.0.2.1/video")
        self.assertIsInstance(
            camera_recording(self.folder, "rtsp://192.0.2.1/video", camera=Mock()),
            SharedStreamRecording,
        )


class PacketFeed:
    def subscribe_packets(self, callback, on_error):
        self.callback, self.on_error = callback, on_error

        def unsubscribe():
            self.callback = None

        return unsubscribe

    def push(self, info, packet):
        if self.callback is not None:
            self.callback(info, packet)


class SharedStreamRecordingTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.source = self.folder / "source.mp4"
        make_video(self.source)
        self.feed = PacketFeed()
        with av.open(str(self.source)) as incoming:
            stream = incoming.streams.video[0]
            self.info = StreamInfo(
                "connection-1",
                stream,
                stream.codec_context.name,
                stream.width,
                stream.height,
                stream.time_base,
                stream.average_rate,
            )
            self.packets = [
                EncodedPacket(
                    bytes(packet),
                    packet.pts,
                    packet.dts,
                    packet.time_base,
                    packet.duration,
                    packet.is_keyframe,
                    100 + index / 50,
                    index,
                )
                for index, packet in enumerate(incoming.demux(stream))
                if packet.size and packet.dts is not None
            ]
        # Every test exercises a source container that is already closed.

    def record(self):
        recorder = SharedStreamRecording(self.folder, self.feed)
        recorder.start(100)
        self.addCleanup(recorder.finish)
        return recorder

    def push_all(self, info=None, packets=None):
        for packet in self.packets if packets is None else packets:
            self.feed.push(info or self.info, packet)

    def events(self, recorder):
        return [
            json.loads(line)
            for line in recorder.timeline_path.read_text(encoding="utf-8").splitlines()
        ]

    def test_shared_packets_preserve_b_frames_after_source_closes(self):
        recorder = self.record()
        self.push_all()
        recorder.finish()
        self.assertEqual(recorder.error, "")
        self.assertEqual(decoded(self.source), decoded(recorder.last_saved_path))
        self.assertIsNone(self.feed.callback)
        events = self.events(recorder)
        done = next(event for event in events if event["type"] == "done")
        self.assertEqual(done["packets"], 32)
        self.assertEqual(done["stream_id"], "connection-1")
        with av.open(str(recorder.last_saved_path)) as output:
            self.assertEqual(output.streams.video[0].average_rate, 50)
            source_pts = sorted(packet.pts for packet in self.packets)
            expected = [
                (pts - self.packets[0].dts) * self.packets[0].time_base for pts in source_pts
            ]
            actual = [frame.pts * frame.time_base for frame in output.decode(video=0)]
        self.assertEqual(actual, expected)

    def test_precise_note_and_final_event_are_distinct(self):
        recorder = self.record()
        self.push_all()
        deadline = monotonic() + 3
        while recorder._base_dts_seconds is None and monotonic() < deadline:
            sleep(0.005)
        packet = self.packets[4]
        frame = SimpleNamespace(
            source_pts=packet.pts,
            time_base=packet.time_base,
            stream_id=self.info.token,
            received_at=packet.received_at,
            sequence=4,
        )
        recorder.note(100.08, ["测试中：1次"], frame=frame, count=1)
        recorder.note(100.08, ["测试结束：1次"], frame=frame, count=1, final=True)
        recorder.finish()
        events = self.events(recorder)
        note = next(event for event in events if event["type"] == "observation")
        self.assertEqual(note["alignment"], "source_pts")
        self.assertEqual(note["source_pts"], packet.pts)
        self.assertEqual(Fraction(note["time_base"]), packet.time_base)
        self.assertEqual(
            note["video_pts_seconds"], float((packet.pts - self.packets[0].dts) * packet.time_base)
        )
        final = next(event for event in events if event.get("final"))
        self.assertEqual(final["type"], "event")
        self.assertEqual(final["alignment"], "event_monotonic")
        self.assertNotIn("source_pts", final)
        self.assertNotIn("video_pts_seconds", final)

    def test_waits_for_keyframe_without_altering_packet_objects(self):
        recorder = self.record()
        first_key = next(
            index for index in range(1, len(self.packets)) if self.packets[index].is_keyframe
        )
        self.push_all(packets=self.packets[1:])
        recorder.finish()
        self.assertEqual(recorder.error, "")
        count = next(event["packets"] for event in self.events(recorder) if event["type"] == "done")
        self.assertEqual(count, len(self.packets) - first_key)
        self.assertEqual(self.packets[0].pts, 0)
        self.assertLess(self.packets[0].dts, 0)

    def test_no_keyframe_does_not_claim_saved(self):
        recorder = self.record()
        self.push_all(packets=[p for p in self.packets if not p.is_keyframe])
        recorder.finish()
        self.assertIn("关键帧", recorder.error)
        self.assertIsNone(recorder.last_saved_path)

    def test_byte_queue_overflow_fails_without_blocking_capture(self):
        recorder = self.record()
        recorder.QUEUE_BYTES = 1
        began = monotonic()
        self.feed.push(self.info, self.packets[0])
        self.assertLess(monotonic() - began, 0.05)
        recorder.finish()
        self.assertIn("缓存已满", recorder.error)
        self.assertIsNone(recorder.last_saved_path)
        self.assertFalse(self.events(recorder)[-1]["saved"])

    def test_packet_queue_overflow_is_reported_and_not_silently_dropped(self):
        recorder = SharedStreamRecording(self.folder, self.feed)
        recorder.QUEUE_PACKETS = 1
        gate = Event()
        original = recorder._record

        def delayed():
            gate.wait(2)
            original()

        with patch.object(recorder, "_record", side_effect=delayed):
            recorder.start(100)
        try:
            self.feed.push(self.info, self.packets[0])
            self.feed.push(self.info, self.packets[1])
        finally:
            gate.set()
            recorder.finish()
        self.assertIn("缓存已满", recorder.error)
        self.assertIsNone(recorder.last_saved_path)

    def test_reconnect_fails_old_attempt_and_allows_new_recording(self):
        recorder = self.record()
        self.feed.push(self.info, self.packets[0])
        new_info = replace(self.info, token="connection-2")
        self.feed.push(new_info, self.packets[1])
        recorder.finish()
        self.assertIn("重新连接", recorder.error)
        self.assertIsNone(recorder.last_saved_path)
        recorder.start(200)
        self.push_all(info=new_info)
        recorder.finish()
        self.assertEqual(recorder.error, "")
        self.assertEqual(decoded(self.source), decoded(recorder.last_saved_path))

    def test_source_disconnect_fails_and_does_not_expose_credentials(self):
        recorder = self.record()
        self.push_all()
        self.feed.on_error("rtsp://admin:secret@192.0.2.1/video")
        recorder.finish()
        self.assertNotIn("secret", recorder.error)
        self.assertIn("中断", recorder.error)
        self.assertIsNone(recorder.last_saved_path)

    def test_source_diagnostics_are_deferred_and_keep_redacted_cause_and_packet_state(self):
        recorder = SharedStreamRecording(self.folder, self.feed)
        gate = Event()
        original = recorder._record

        def delayed():
            gate.wait(2)
            original()

        logger = Mock()
        with (
            patch.object(recorder, "_record", side_effect=delayed),
            patch("sport_vision.media.stream_recording.logging.getLogger", return_value=logger),
        ):
            recorder.start(100)
            try:
                packet = self.packets[0]
                self.feed.push(self.info, packet)
                self.feed.on_error(
                    "读取超时：rtsp://admin:private-password@192.0.2.1/video?token=private-token"
                )
                logger.error.assert_not_called()
                self.assertFalse(any(e["type"] == "diagnostic" for e in self.events(recorder)))
            finally:
                gate.set()
                recorder.finish()
        diagnostics = [e for e in self.events(recorder) if e["type"] == "diagnostic"]
        self.assertEqual(len(diagnostics), 1)
        diagnostic = diagnostics[0]
        self.assertIn("读取超时", diagnostic["source_error"])
        self.assertEqual(diagnostic["attempt_id"], self.folder.name)
        self.assertEqual(diagnostic["stream_id"], "connection-1")
        self.assertEqual(diagnostic["last_packet"]["sequence"], packet.sequence)
        self.assertEqual(diagnostic["last_packet"]["dts"], packet.dts)
        self.assertEqual(diagnostic["queued_packets"], 1)
        self.assertEqual(diagnostic["queued_bytes"], len(packet.data))
        self.assertFalse(self.events(recorder)[-1]["saved"])
        self.assertEqual(
            json.loads(logger.error.call_args.args[1])["video"], str(recorder.last_path)
        )
        for content in (json.dumps(diagnostics), str(logger.error.call_args)):
            self.assertNotIn("private-password", content)
            self.assertNotIn("private-token", content)
        self.assertIsNone(recorder.last_saved_path)

    def test_start_failure_keeps_native_details_in_client_log(self):
        recorder = SharedStreamRecording(self.folder, self.feed)
        with (
            self.assertLogs("sport_vision.client", level="ERROR") as captured,
            patch(
                "sport_vision.media.stream_recording.os.open",
                side_effect=OSError(28, "磁盘写满 rtsp://admin:private-password@192.0.2.1/video"),
            ),
        ):
            recorder.start(100)
            recorder.finish()
        text = "\n".join(captured.output)
        self.assertIn("启动录像", text)
        self.assertIn("错误码=28", text)
        self.assertIn("磁盘写满", text)
        self.assertIn("Traceback", text)
        self.assertNotIn("private-password", text)
        self.assertIsNone(recorder.last_saved_path)

    def test_container_failures_log_native_cause_and_preserve_failed_state(self):
        for operation in ("mux", "close"):
            with self.subTest(operation=operation):
                container = av.open(str(self.folder / f"failed-{operation}.mp4"), "w", format="mp4")
                self.addCleanup(container.close)
                outgoing = Mock(wraps=container)
                getattr(outgoing, operation).side_effect = OSError(
                    28, "写盘失败 rtsp://admin:private-password@192.0.2.1/video"
                )
                with (
                    self.assertLogs("sport_vision.client", level="ERROR") as captured,
                    patch("av.open", return_value=outgoing),
                ):
                    recorder = self.record()
                    self.feed.push(self.info, self.packets[0])
                    recorder.finish()
                text = "\n".join(captured.output)
                self.assertIn("错误码=28", text)
                self.assertIn("写盘失败", text)
                self.assertNotIn("private-password", text)
                diagnostic = next(e for e in self.events(recorder) if e["type"] == "diagnostic")
                self.assertIn("OSError", diagnostic["details"])
                self.assertIn("错误码=28", diagnostic["details"])
                self.assertNotIn("private-password", diagnostic["details"])
                self.assertIsNone(recorder.last_saved_path)
                self.assertFalse(self.events(recorder)[-1]["saved"])

    def test_diagnostic_output_failure_does_not_break_recording_cleanup(self):
        recorder = self.record()
        self.push_all()
        logger = Mock()
        logger.error.side_effect = OSError("日志磁盘不可用")
        original = recorder._log

        def fail_diagnostic(kind, **fields):
            if kind == "diagnostic":
                raise OSError("日志磁盘不可用")
            return original(kind, **fields)

        with (
            patch.object(recorder, "_log", side_effect=fail_diagnostic),
            patch("sport_vision.media.stream_recording.logging.getLogger", return_value=logger),
        ):
            self.feed.on_error("连接重置")
            recorder.finish()
        self.assertIn("中断", recorder.error)
        self.assertIsNone(recorder.last_saved_path)
        self.assertIsNone(recorder._journal)
        self.assertFalse(recorder._thread.is_alive())
        self.assertFalse(self.events(recorder)[-1]["saved"])

    def test_missing_packet_is_failure(self):
        recorder = self.record()
        self.push_all(packets=[self.packets[0], *self.packets[2:]])
        recorder.finish()
        self.assertTrue(recorder.error)
        self.assertIsNone(recorder.last_saved_path)

    def test_validation_failure_never_reports_saved(self):
        recorder = self.record()
        self.push_all()
        with patch(
            "sport_vision.media.situp_recording.AttemptVideo._validate_video",
            side_effect=OSError("无法解码最后一帧。"),
        ):
            recorder.finish()
        self.assertTrue(recorder.error)
        self.assertIsNone(recorder.last_saved_path)

    def test_timestamp_reversal_is_failure_even_with_contiguous_packets(self):
        recorder = self.record()
        self.push_all(packets=[self.packets[0], replace(self.packets[1], dts=self.packets[0].dts)])
        recorder.finish()
        self.assertTrue(recorder.error)
        self.assertIsNone(recorder.last_saved_path)

    def test_blocked_writer_finish_is_bounded_and_cannot_restart_over_it(self):
        recorder = SharedStreamRecording(self.folder, self.feed)
        recorder.STOP_TIMEOUT = 0.02
        entered, release = Event(), Event()
        original = recorder._log

        def block_header(kind, **fields):
            if kind == "started":
                with recorder._journal_lock:
                    entered.set()
                    release.wait(3)
            return original(kind, **fields)

        with patch.object(recorder, "_log", side_effect=block_header):
            recorder.start(100)
            self.feed.push(self.info, self.packets[0])
            self.assertTrue(entered.wait(2))
            began = monotonic()
            try:
                recorder.finish()
                self.assertLess(monotonic() - began, 0.3)
                self.assertIn("超时", recorder.error)
                self.assertIsNone(recorder.last_saved_path)
                previous = recorder.last_path
                recorder.start(101)
                self.assertEqual(recorder.last_path, previous)
                self.assertIn("仍在收尾", recorder.error)
            finally:
                release.set()
                recorder._thread.join(3)
        self.assertFalse(recorder._thread.is_alive())
        self.assertIsNone(recorder._journal)


if __name__ == "__main__":
    unittest.main()
