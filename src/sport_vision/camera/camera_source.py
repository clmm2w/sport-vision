"""Camera source parsing shared by live tests, preview and calibration."""

import hashlib
from argparse import ArgumentTypeError
import os
import re
from urllib.parse import quote, urlsplit

import cv2


CameraSource = int | str
NETWORK_OPEN_TIMEOUT_MS = 5000
NETWORK_READ_TIMEOUT_MS = 3000
SOURCE_HELP = "本地摄像头编号（0、1 等）、RTSP 地址，或保存 RTSP 地址的 env:变量名"


def validate_camera_source(source: CameraSource) -> CameraSource:
    if type(source) is int and source >= 0:
        return source
    if isinstance(source, str):
        if re.fullmatch(r"env:[A-Za-z_][A-Za-z0-9_]*", source):
            return source
        try:
            url = urlsplit(source)
            if (
                url.scheme.lower() in ("rtsp", "rtsps")
                and url.hostname
                and (url.port is None or 1 <= url.port <= 65535)
                and not url.fragment
                and not any(c.isspace() for c in source)
            ):
                return source
        except ValueError:
            pass
    # Never echo input: RTSP URLs can contain passwords.
    raise ValueError("请提供非负摄像头编号、RTSP 地址，或 env:变量名。")


def hikvision_url(host, port, username, password, channel=1, substream=False):
    """Encode credentials so characters such as @, # and : remain valid."""
    host = host.strip()
    try:
        parsed = urlsplit("//" + host)
        if (
            not parsed.hostname
            or parsed.username is not None
            or parsed.port is not None
            or parsed.path
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError()
        port, channel = int(port), int(channel)
        if not 1 <= port <= 65535 or not 1 <= channel <= 999:
            raise ValueError()
        if not username or not password:
            raise ValueError()
        stream = channel * 100 + (2 if substream else 1)
        url = f"rtsp://{quote(username, safe='')}:{quote(password, safe='')}@{host}:{port}/Streaming/Channels/{stream}"
        validate_camera_source(url)
        return url
    except (TypeError, ValueError):
        raise ValueError(
            "请填写有效的摄像头 IP、端口（1–65535）、通道（1–999）、用户名和密码。"
        ) from None


def parse_camera_source(value: str) -> CameraSource:
    if re.fullmatch(r"[0-9]+", value):
        return int(value)
    try:
        return validate_camera_source(value)
    except ValueError as error:
        raise ArgumentTypeError(str(error)) from None


def resolve_camera_source(source: CameraSource) -> CameraSource:
    source = validate_camera_source(source)
    if isinstance(source, str) and source.startswith("env:"):
        value = os.environ.get(source[4:], "")
        try:
            validate_camera_source(value)
            if value.startswith("env:"):
                raise ValueError("不支持嵌套的摄像头环境变量引用。")
        except ValueError:
            raise ValueError(f"启动前请将 {source[4:]} 设置为摄像头的 RTSP 地址。") from None
        return value
    return source


def camera_label(source: CameraSource) -> str:
    source = resolve_camera_source(source)
    if type(source) is int:
        return str(source)
    url = urlsplit(source)
    return f"网络摄像头 {url.hostname}:{url.port or 554}"


def camera_lock_name(source: CameraSource) -> str:
    source = resolve_camera_source(source)
    if type(source) is int:
        return f"camera-{source}.lock"
    url = urlsplit(source)
    # Reserve both Hikvision streams together, but allow separate NVR channels.
    path = url.path.rstrip("/")
    channel = re.fullmatch(r"(?i)(?:/ISAPI)?/Streaming/Channels/(\d+)", path)
    if channel:
        path = f"/hikvision/channel/{int(channel[1]) // 100}"
    endpoint = f"{url.hostname.lower()}:{url.port or 554}{path}"
    digest = hashlib.sha256(endpoint.encode("utf-8")).hexdigest()
    return f"network-{digest}.lock"


def open_camera(source: CameraSource):
    source = resolve_camera_source(source)
    if type(source) is int:
        return cv2.VideoCapture(source)
    try:
        return cv2.VideoCapture(
            source,
            cv2.CAP_FFMPEG,
            [
                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
                NETWORK_OPEN_TIMEOUT_MS,
                cv2.CAP_PROP_READ_TIMEOUT_MSEC,
                NETWORK_READ_TIMEOUT_MS,
            ],
        )
    except cv2.error:
        raise RuntimeError("无法通过 FFmpeg 打开网络摄像头，请检查 OpenCV 和 RTSP 设置。") from None


def validate_saved_camera(source: CameraSource) -> None:
    validate_camera_source(source)
    if isinstance(source, str) and not source.startswith("env:"):
        url = urlsplit(source)
        if url.username is not None or url.password is not None or url.query:
            raise ValueError(
                "保存校准时请使用 --camera env:SPORT_VISION_CAMERA_URL，"
                "避免将摄像头账号密码写入 calibration.json。"
            )
