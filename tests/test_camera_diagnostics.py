"""断流诊断保留原生错误与现场状态，不暴露连接凭据。"""

from collections import deque
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import av

from sport_vision.camera.camera_feed import CameraFeed
from sport_vision.camera.network_feed import _capture_diagnostics, read_network
from tests.helpers.videos import make_video


class CameraDiagnosticsTests(unittest.TestCase):
    source = "rtsp://admin:private-password@192.0.2.1/video?token=private-token"

    def test_generic_network_error_keeps_original_exception_only_in_redacted_log(self):
        feed = CameraFeed(self.source)
        error = av.error.TimeoutError(110, "读取超时 " + self.source)
        with (
            patch("sport_vision.camera.network_feed.read_network", side_effect=error),
            self.assertLogs("sport_vision.client", level="INFO") as captured,
        ):
            feed._read()
        text = "\n".join(captured.output)
        self.assertEqual(feed.error, "网络摄像头连接或解码失败，请检查设备和网络。")
        self.assertIn("TimeoutError", text)
        self.assertIn("Errno 110", text)
        self.assertIn("Traceback", text)
        self.assertIn("192.0.2.1", text)
        self.assertIn("connection_attempt", text)
        self.assertNotIn("private-password", text)
        self.assertNotIn("private-token", text)

    def test_retry_records_attempts_and_active_shutdown_is_distinct(self):
        feed = CameraFeed(self.source, retry=True)

        def reconnect(_feed):
            if feed._connection_attempt == 1:
                raise av.error.TimeoutError(110, "连接超时")
            feed._stop.set()

        with (
            patch("sport_vision.camera.network_feed.read_network", side_effect=reconnect),
            patch.object(feed._stop, "wait", return_value=False),
            self.assertLogs("sport_vision.client", level="INFO") as captured,
        ):
            feed._read()
        self.assertEqual(feed._connection_attempt, 2)
        self.assertIn("准备重连", "\n".join(captured.output))
        self.assertEqual(sum(record.levelname == "ERROR" for record in captured.records), 1)

    def test_ffmpeg_history_is_bounded_redacted_and_preserved_on_exception(self):
        history = deque(maxlen=12)
        records = [(av.logging.WARNING, "rtsp", f"警告 {i} {self.source}") for i in range(30)]
        records.append((av.logging.INFO, "rtsp", "普通输出"))
        with patch(
            "sport_vision.camera.network_feed.av.logging.Capture", return_value=nullcontext(records)
        ):
            with self.assertRaisesRegex(RuntimeError, "模拟中断"):
                with _capture_diagnostics(history):
                    raise RuntimeError("模拟中断")
        self.assertEqual(len(history), 12)
        self.assertIn("警告 18", history[0])
        self.assertIn("警告 29", history[-1])
        self.assertNotIn("普通输出", str(history))
        self.assertNotIn("private-password", str(history))
        self.assertNotIn("private-token", str(history))

    def test_demux_failure_logs_native_error_and_last_packet_metadata(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        source = directory / "source.mp4"
        make_video(source)
        original_open = av.open
        incoming = original_open(str(source))
        feed = CameraFeed(self.source)

        class InterruptedInput:
            streams = incoming.streams

            def demux(self, stream):
                yield next(incoming.demux(stream))
                raise av.error.TimeoutError(110, "接收超时 " + CameraDiagnosticsTests.source)

            def close(self):
                incoming.close()

        with (
            patch(
                "sport_vision.camera.network_feed.av.open",
                side_effect=lambda value, *args, **kwargs: (
                    InterruptedInput()
                    if value == str(source)
                    else original_open(value, *args, **kwargs)
                ),
            ),
            self.assertLogs("sport_vision.client", level="INFO") as captured,
            self.assertRaises(av.error.TimeoutError),
        ):
            read_network(feed, source)
        text = "\n".join(captured.output)
        self.assertIn("阶段=接收视频包", text)
        self.assertIn("TimeoutError", text)
        self.assertIn("错误码=110", text)
        self.assertIn("last_packet_sequence", text)
        self.assertIn("last_packet_dts", text)
        self.assertIn("stream_id", text)
        self.assertNotIn("private-password", text)
        self.assertNotIn("private-token", text)

    def test_decode_failure_logs_original_exception_and_packet_before_normalization(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        source = directory / "source.mp4"
        make_video(source)
        feed = CameraFeed(self.source)

        def decode(_packet):
            raise av.error.InvalidDataError(1094995529, "损坏视频 " + self.source)

        context = SimpleNamespace(decode=decode, is_hwaccel=False)
        with (
            patch("sport_vision.camera.network_feed._decoder", return_value=context),
            self.assertLogs("sport_vision.client", level="INFO") as captured,
            self.assertRaisesRegex(RuntimeError, "视频解码失败"),
        ):
            read_network(feed, source)
        text = "\n".join(captured.output)
        self.assertIn("摄像头解码结束（异常中断）", text)
        self.assertIn("InvalidDataError", text)
        self.assertIn("1094995529", text)
        self.assertIn("当前解码包", text)
        self.assertIn("队列=", text)
        self.assertNotIn("private-password", text)
        self.assertNotIn("private-token", text)

    def test_timestamp_rollback_logs_invalid_and_last_valid_packet(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        source = directory / "source.mp4"
        make_video(source)
        original_open = av.open
        incoming = original_open(str(source))
        feed = CameraFeed(self.source)
        last_valid = {}
        invalid = {}

        class RewoundInput:
            streams = incoming.streams

            def demux(self, stream):
                for index, packet in enumerate(incoming.demux(stream)):
                    if index == 0:
                        last_valid.update(pts=packet.pts, dts=packet.dts)
                    elif index == 1:
                        packet.dts = last_valid["dts"] - 1
                        invalid.update(
                            pts=packet.pts,
                            dts=packet.dts,
                            time_base=str(packet.time_base),
                            size=packet.size,
                            is_keyframe=packet.is_keyframe,
                        )
                    yield packet

            def close(self):
                incoming.close()

        with (
            patch(
                "sport_vision.camera.network_feed.av.open",
                side_effect=lambda value, *args, **kwargs: (
                    RewoundInput()
                    if value == str(source)
                    else original_open(value, *args, **kwargs)
                ),
            ),
            self.assertLogs("sport_vision.client", level="ERROR") as captured,
            self.assertRaisesRegex(RuntimeError, "时间戳发生回退"),
        ):
            read_network(feed, source)
        snapshot = feed.diagnostic_snapshot()
        self.assertEqual(snapshot["current_packet"], invalid)
        self.assertEqual(snapshot["last_packet_sequence"], 1)
        self.assertEqual(snapshot["last_packet_pts"], last_valid["pts"])
        self.assertEqual(snapshot["last_packet_dts"], last_valid["dts"])
        text = "\n".join(captured.output)
        self.assertIn(f"'current_packet': {invalid}", text)
        self.assertIn(f"'last_packet_dts': {last_valid['dts']}", text)

    def test_stop_during_network_read_is_logged_as_active_shutdown(self):
        feed = CameraFeed(self.source)

        def stop(*args, **kwargs):
            feed._stop.set()
            raise av.error.TimeoutError(110, "读取已取消")

        with (
            patch("sport_vision.camera.network_feed.av.open", side_effect=stop),
            self.assertLogs("sport_vision.client", level="INFO") as captured,
            self.assertRaises(av.error.TimeoutError),
        ):
            read_network(feed)
        self.assertIn("主动关闭", "\n".join(captured.output))
        self.assertTrue(all(record.levelname == "INFO" for record in captured.records))


if __name__ == "__main__":
    unittest.main()
