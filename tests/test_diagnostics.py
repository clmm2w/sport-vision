"""日志及异常堆栈不得泄漏摄像头连接凭据。"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from sport_vision.application.diagnostics import configure_logging, redact
from sport_vision.common.diagnostics import exception_details


class DiagnosticsTests(unittest.TestCase):
    def test_native_exception_details_preserve_cause_codes_and_hide_all_url_fields(self) -> None:
        url = "rtsp://diagnostic-user:p%40ss@192.168.1.20/live?token=private-token&channel=2"
        try:
            try:
                error = OSError(110, "读取超时", url)
                error.log = (16, "rtsp", f"读取失败：{url}")
                raise error
            except OSError as cause:
                raise RuntimeError("网络摄像头连接或解码失败") from cause
        except RuntimeError as error:
            output = exception_details(error)
            native = exception_details(error.__cause__)
        for text in (output, native):
            self.assertIn("110", text)
            self.assertIn("读取超时", text)
            self.assertIn("192.168.1.20", text)
            self.assertNotIn("diagnostic-user", text)
            self.assertNotIn("p%40ss", text)
            self.assertNotIn("private-token", text)
        self.assertIn("RuntimeError", output)
        self.assertIn("FFmpeg 日志", native)
        self.assertIn("channel=2", native)

    def test_url_credentials_with_embedded_at_are_hidden(self) -> None:
        output = redact("rtsp://camera-user:pass@word@192.168.1.20/live")
        self.assertEqual(output, "rtsp://[凭据已隐藏]@192.168.1.20/live")

    def test_repeated_redaction_keeps_diagnostic_json_readable(self) -> None:
        data = {
            "camera": "rtsp://user:private-pass@192.168.1.20/live?token=private-token",
            "stream_id": "stream-after-camera",
        }
        output = redact(redact(json.dumps(data, ensure_ascii=False)))
        parsed = json.loads(output)
        self.assertEqual(parsed["stream_id"], "stream-after-camera")
        self.assertIn("192.168.1.20", parsed["camera"])
        self.assertNotIn("private-pass", output)
        self.assertNotIn("private-token", output)

    def test_redact_preserves_device_location_and_removes_url_credentials(self) -> None:
        for source in (
            "rtsp://admin:p%40ss@192.168.1.20:554/Streaming/Channels/101",
            "RTSPS://operator:secret@[::1]:554/live",
            "https://user:password@example.test/live?password=query-secret&token=token-secret&channel=2",
        ):
            with self.subTest(source=source):
                output = redact(RuntimeError(source))
                for secret in (
                    "admin:",
                    "p%40ss",
                    "operator:",
                    "user:",
                    "query-secret",
                    "token-secret",
                ):
                    self.assertNotIn(secret, output)
                self.assertIn("[凭据已隐藏]", output)
        self.assertIn("channel=2", redact(source))

    def test_native_error_traceback_and_parameterized_message_are_both_redacted(self) -> None:
        with TemporaryDirectory() as directory:
            logger = configure_logging(Path(directory))
            try:
                url = "rtsp://root:p%40ss@192.168.1.12/live?password=private&token=token-private"
                try:
                    raise RuntimeError(url)
                except RuntimeError:
                    logger.exception("摄像头连接失败：%s", url)
                for handler in logger.handlers:
                    handler.flush()
                output = (Path(directory) / "client.log").read_text(encoding="utf-8")
                for secret in ("root:", "p%40ss", "token-private", "=private"):
                    self.assertNotIn(secret, output)
                self.assertIn("RuntimeError", output)
                self.assertIn("192.168.1.12/live", output)
                self.assertIn("摄像头连接失败", output)
            finally:
                for handler in list(logger.handlers):
                    logger.removeHandler(handler)
                    handler.close()
