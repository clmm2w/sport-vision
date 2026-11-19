"""客户端日志与错误展示，避免视频地址中的凭据进入日志。"""

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from sport_vision.common.diagnostics import redact as redact


class _PrivateFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        # Format first: native decoder exceptions can include the URL in a traceback.
        return redact(super().format(record))


def configure_logging(directory: Path) -> logging.Logger:
    """为当前客户端建立有容量上限的 UTF-8 日志。"""
    directory.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("sport_vision.client")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    destination = (directory / "client.log").resolve()
    for handler in list(logger.handlers):
        if isinstance(handler, RotatingFileHandler):
            if Path(handler.baseFilename) == destination:
                return logger
            logger.removeHandler(handler)
            handler.close()
    handler = RotatingFileHandler(destination, maxBytes=1_000_000, backupCount=3, encoding="utf-8")
    handler.setFormatter(
        _PrivateFormatter("%(asctime)s %(levelname)s [%(threadName)s] %(message)s")
    )
    logger.addHandler(handler)
    return logger
