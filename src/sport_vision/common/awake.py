"""录像期间临时保持系统唤醒，不修改用户的电源计划。"""

from contextlib import contextmanager
import ctypes
import logging
import os

from sport_vision.common.diagnostics import exception_details


_CONTINUOUS = 0x80000000
_SYSTEM_REQUIRED = 0x00000001


def _set_execution_state(flags: int) -> int:
    library = ctypes.WinDLL("kernel32", use_last_error=True)
    function = library.SetThreadExecutionState
    function.argtypes = (ctypes.c_uint,)
    function.restype = ctypes.c_uint
    previous = function(flags)
    if not previous:
        raise ctypes.WinError(ctypes.get_last_error())
    return previous


@contextmanager
def keep_system_awake():
    """在调用线程申请系统唤醒，允许息屏；必须在同一线程退出。"""
    if os.name != "nt":
        yield False
        return
    logger = logging.getLogger("sport_vision.client")
    try:
        previous = _set_execution_state(_CONTINUOUS | _SYSTEM_REQUIRED)
    except OSError as error:
        logger.warning("无法保持系统唤醒，请检查电脑睡眠设置。\n%s", exception_details(error))
        yield False
        return
    try:
        yield True
    finally:
        try:
            _set_execution_state(previous | _CONTINUOUS)
        except OSError as error:
            logger.warning("恢复线程电源状态失败。\n%s", exception_details(error))
