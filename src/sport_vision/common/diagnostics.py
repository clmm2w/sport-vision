"""采集、录像及客户端共用的脱敏异常诊断。"""

import re
import traceback


def redact(text: object) -> str:
    """清除 RTSP/HTTP 凭据和 URL 查询参数中的敏感内容。"""
    value = str(text)
    value = re.sub(r"(?i)((?:rtsps?|https?)://)[^\s/]*@", r"\1[凭据已隐藏]@", value)
    return re.sub(
        r"(?i)([?&](?:password|passwd|token|secret|key)=)[^&\s\"'\\<>]+", r"\1[已隐藏]", value
    )


def exception_details(error: BaseException) -> str:
    """保留原始堆栈及原生错误信息，在交给任何日志接收器前脱敏。"""
    details = [f"异常类型={type(error).__name__}"]
    for attribute, label in (
        ("errno", "错误码"),
        ("strerror", "系统说明"),
        ("filename", "关联文件"),
        ("log", "FFmpeg 日志"),
    ):
        try:
            value = getattr(error, attribute, None)
        except Exception:
            continue
        if value is not None:
            details.append(f"{label}={value}")
    details.append("".join(traceback.format_exception(error)))
    # Bound unusually large native errors only after removing full credentials.
    return redact("\n".join(details))[-32_768:]
