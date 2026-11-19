"""真实原生日志回调的脱敏、线程隔离与一次性初始化检查。"""

from collections import deque
import logging
from threading import Barrier, Thread
import unittest
from unittest.mock import patch

import av

from sport_vision.camera.network_feed import _capture_diagnostics
from sport_vision.common.ffmpeg_logging import initialize_ffmpeg_logging


class _Records(logging.Handler):
    def __init__(self):
        super().__init__()
        self.records = []

    def emit(self, record):
        self.records.append(record)


class FFmpegLoggingTests(unittest.TestCase):
    source = "rtsp://admin:private-password@192.0.2.1/video?token=private-token"

    def setUp(self):
        self.enterContext(patch("sport_vision.common.ffmpeg_logging._initialized", False))
        previous_level = av.logging.get_level()
        self.addCleanup(av.logging.set_level, previous_level)
        previous_repeated = av.logging.get_skip_repeated()
        self.addCleanup(av.logging.set_skip_repeated, previous_repeated)
        av.logging.set_skip_repeated(False)
        av.logging.set_level(None)
        for name in ("libav", "sport_vision.client"):
            logger = logging.getLogger(name)
            previous = (logger.handlers[:], logger.level, logger.propagate, logger.disabled)

            def restore(logger=logger, previous=previous):
                logger.handlers[:] = previous[0]
                logger.setLevel(previous[1])
                logger.propagate, logger.disabled = previous[2:]

            self.addCleanup(restore)
        self.output = _Records()
        client = logging.getLogger("sport_vision.client")
        client.handlers[:] = [self.output]
        client.setLevel(logging.DEBUG)
        client.propagate = False
        client.disabled = False

    def assert_private(self, value):
        text = str(value)
        self.assertNotIn("private-password", text)
        self.assertNotIn("private-token", text)
        self.assertIn("192.0.2.1", text)

    def test_real_native_warning_is_captured_and_redacted_from_disabled_default(self):
        history = deque(maxlen=12)
        with _capture_diagnostics(history):
            av.logging.log(av.logging.WARNING, "rtsp", "接收异常 " + self.source)
            av.logging.log(av.logging.INFO, "rtsp", "普通输出")
        self.assertEqual(av.logging.get_level(), av.logging.WARNING)
        self.assertEqual(len(history), 1)
        self.assertIn("接收异常", history[0])
        self.assert_private(history)
        self.assertEqual(self.output.records, [])

    def test_uncaptured_warning_redacts_component_message_and_forwarded_arguments(self):
        native = logging.getLogger("libav")
        old_output = _Records()
        native.handlers[:] = [old_output]
        native.propagate = True
        initialize_ffmpeg_logging()
        av.logging.log(av.logging.WARNING, "rtsp " + self.source, "原生警告 " + self.source)
        self.assertEqual(old_output.records, [])
        self.assertFalse(native.propagate)
        self.assertEqual(len(self.output.records), 1)
        record = self.output.records[0]
        self.assert_private((record.name, record.msg, record.args, record.getMessage()))
        self.assertIn("FFmpeg 原生诊断", record.getMessage())

    def test_concurrent_captures_are_local_and_initialize_global_level_once(self):
        barrier = Barrier(2, timeout=5)
        histories = {name: deque(maxlen=12) for name in ("甲", "乙")}
        failures = []

        def capture(name):
            try:
                with _capture_diagnostics(histories[name]):
                    barrier.wait()
                    av.logging.log(av.logging.WARNING, "rtsp", name + "机位 " + self.source)
                    barrier.wait()
            except Exception as error:
                failures.append(error)

        with patch(
            "sport_vision.common.ffmpeg_logging.av.logging.set_level", wraps=av.logging.set_level
        ) as set_level:
            threads = [Thread(target=capture, args=(name,), daemon=True) for name in histories]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=10)
            self.assertTrue(all(not thread.is_alive() for thread in threads))
            self.assertEqual(failures, [])
            set_level.assert_called_once_with(av.logging.WARNING)
        self.assertEqual(av.logging.get_level(), av.logging.WARNING)
        for name, history in histories.items():
            self.assertEqual(len(history), 1)
            self.assertIn(name + "机位", history[0])
            self.assertNotIn(("乙" if name == "甲" else "甲") + "机位", history[0])
            self.assert_private(history)
        self.assertEqual(self.output.records, [])

    def test_existing_verbose_level_is_kept_without_restoring_between_captures(self):
        av.logging.set_level(av.logging.VERBOSE)
        with patch(
            "sport_vision.common.ffmpeg_logging.av.logging.set_level", wraps=av.logging.set_level
        ) as set_level:
            for _ in range(2):
                with _capture_diagnostics(deque(maxlen=12)):
                    pass
            set_level.assert_not_called()
        self.assertEqual(av.logging.get_level(), av.logging.VERBOSE)


if __name__ == "__main__":
    unittest.main()
