"""启用原生诊断，并在日志离开 FFmpeg 回调前清除连接凭据。"""

import logging
from threading import Lock

import av

from sport_vision.common.diagnostics import redact


_initialize_lock = Lock()
_initialized = False


class _RedactedNativeHandler(logging.Handler):
    def emit(self, record):
        # 不转发原始 LogRecord：其它接收器连参数与组件名也只能看到脱敏内容。
        # 回调内的日志故障不能冒泡到 PyAV，否则其应急输出会再次打印原始消息。
        try:
            component = redact(record.name.removeprefix("libav."))
            message = redact(record.getMessage())
            logging.getLogger("sport_vision.client").log(
                record.levelno, "FFmpeg 原生诊断（%s）：%s", component, message
            )
        except Exception:
            return


def initialize_ffmpeg_logging():
    """每个进程只初始化一次；并发采集不切换或恢复全局日志级别。"""
    global _initialized
    if _initialized:
        return
    with _initialize_lock:
        if _initialized:
            return
        native_logger = logging.getLogger("libav")
        # 应用接管这个原生出口。先封住向根日志的传播，再启用 PyAV 回调，
        # 避免未被线程局部 Capture 接住的消息直接进入终端或其它原始接收器。
        native_logger.propagate = False
        native_logger.handlers[:] = [_RedactedNativeHandler()]
        native_logger.setLevel(logging.WARNING)
        native_logger.disabled = False
        level = av.logging.get_level()
        if level is None or level < av.logging.WARNING:
            av.logging.set_level(av.logging.WARNING)
        _initialized = True
