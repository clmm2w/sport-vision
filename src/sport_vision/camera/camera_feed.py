"""Read live camera frames independently of scoring and GUI updates."""

from contextlib import contextmanager
import logging
import os
from pathlib import Path
from threading import Event, Thread, Lock
from time import monotonic
from math import isfinite

import cv2
import numpy as np

from sport_vision.camera.camera_source import (
    CameraSource,
    camera_label,
    camera_lock_name,
    open_camera,
    resolve_camera_source,
)
from sport_vision.camera.camera_frames import CameraFrame, received_time
from sport_vision.common.frame_rate import FrameRate
from sport_vision.common.diagnostics import exception_details, redact
from uuid import uuid4

if os.name == "nt":
    import msvcrt
else:
    import fcntl


CAMERA_LOCK_DIRECTORY = Path.home() / ".cache" / "sport-vision" / "camera-locks"


class CameraAuthenticationError(RuntimeError):
    """账号配置问题需要人工修改，不应不断重试同一组凭据。"""


@contextmanager
def reserve_camera(index: CameraSource):
    """Reserve a local or 网络摄像头 across this user's processes and data folders.

    Lock files deliberately remain in place: deleting one while another
    process is waiting could give two processes locks on different inodes.
    """
    name = camera_lock_name(index)
    CAMERA_LOCK_DIRECTORY.mkdir(parents=True, mode=0o700, exist_ok=True)
    descriptor = os.open(CAMERA_LOCK_DIRECTORY / name, os.O_CREAT | os.O_RDWR, 0o600)
    with os.fdopen(descriptor, "ab") as lock:
        try:
            if os.name == "nt":
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            if error.errno not in (11, 13, 35, 36):
                raise
            raise ValueError(f"摄像头 {camera_label(index)} 已被其他测试或校准占用。") from error
        try:
            yield
        finally:
            if os.name == "nt":
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


class CameraFeed:
    """Keep GUI and the frame watchdog responsive even if a camera read stalls."""

    def __init__(
        self,
        index: CameraSource,
        retry: bool = False,
        *,
        decode_max_side: int | None = None,
        hardware_decode: bool = False,
        read_grace: float = 0,
    ) -> None:
        if decode_max_side is not None and (
            type(decode_max_side) is not int or decode_max_side <= 0
        ):
            raise ValueError("解码画面边长必须是正整数。")
        if not isfinite(read_grace) or read_grace < 0:
            raise ValueError("读帧重试时间必须为有限非负数。")
        self._read_grace = read_grace
        self.latest = None
        self.error = ""
        self.fps = 50.0
        self._receive_rate = FrameRate()
        self.decode_max_side = decode_max_side
        self.hardware_decode = hardware_decode
        self.decoder_backend = "software_decode"
        self._hardware_decode_failed = False
        self._connection_attempt = 0
        self._network_diagnostics = {}
        self._index = index
        self._retry = retry
        self._stop = Event()
        self._reservation = None
        self.stream_info = None
        self._subscribers = {}
        self._subscribers_lock = Lock()
        self._thread = Thread(target=self._run, daemon=True)

    @property
    def receive_fps(self) -> float:
        """实际接收且完成解码的帧率；与推理、预览的轮询频率无关。"""
        return self._receive_rate.value() if not self.error else 0.0

    def note_received_frame(self, now: float | None = None) -> None:
        self._receive_rate.record(now)

    def diagnostic_snapshot(self) -> dict:
        """读取内存中的断流上下文；不访问相机、凭据存储或磁盘。"""
        now = monotonic()
        latest = self.latest
        info = self.stream_info
        data = {
            **self._network_diagnostics,
            "camera": camera_label(self._index),
            "connection_attempt": self._connection_attempt,
            "stream_id": self._network_diagnostics.get(
                "stream_id", getattr(latest, "stream_id", info.token if info is not None else None)
            ),
            "decoder_backend": self.decoder_backend,
            "stop_requested": self._stop.is_set(),
        }
        if latest is not None:
            data.update(
                last_frame_sequence=getattr(latest, "sequence", None),
                last_frame_source_pts=getattr(latest, "source_pts", None),
                last_frame_captured_at=latest[0],
                last_frame_received_at=received_time(latest, now),
            )
        for kind in ("packet", "frame"):
            received_at = data.get(f"last_{kind}_received_at")
            if received_at is not None:
                data[f"last_{kind}_age_seconds"] = round(max(0, now - received_at), 3)
        return data

    def __enter__(self):
        if self._reservation is not None:
            raise ValueError("当前视频源已打开摄像头。")
        # Resolve once so a reconnect cannot switch cameras while retaining a
        # reservation for a different endpoint.
        self._index = resolve_camera_source(self._index)
        reservation = reserve_camera(self._index)
        reservation.__enter__()
        self._reservation = reservation
        try:
            self._thread.start()
        except BaseException:
            self._release_reservation()
            raise
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=1)

    def _release_reservation(self) -> None:
        reservation, self._reservation = self._reservation, None
        if reservation is not None:
            reservation.__exit__(None, None, None)

    def _run(self) -> None:
        try:
            self._read()
        finally:
            # _read owns VideoCapture, including its release(). A blocked read
            # may outlive __exit__'s bounded join and must keep its reservation.
            self._release_reservation()

    def subscribe_packets(self, callback, on_error):
        key = object()
        with self._subscribers_lock:
            self._subscribers[key] = (callback, on_error)

        def unsubscribe():
            with self._subscribers_lock:
                self._subscribers.pop(key, None)

        return unsubscribe

    def _publish_packet(self, info, packet):
        with self._subscribers_lock:
            listeners = list(self._subscribers.values())
        for callback, on_error in listeners:
            try:
                callback(info, packet)
            except Exception as error:
                logging.getLogger("sport_vision.client").error(
                    "录像接收回调异常；相机状态=%s\n%s",
                    self.diagnostic_snapshot(),
                    exception_details(error),
                )
                on_error("录像接收失败，请检查保存目录和设备负载。")

    def _stream_failed(self, message):
        with self._subscribers_lock:
            listeners = list(self._subscribers.values())
        for _, on_error in listeners:
            try:
                on_error(message)
            except Exception as error:
                logging.getLogger("sport_vision.client").error(
                    "通知录像中断失败；相机状态=%s\n%s",
                    self.diagnostic_snapshot(),
                    exception_details(error),
                )

    def _read(self) -> None:
        logger = logging.getLogger("sport_vision.client")
        while not self._stop.is_set():
            self._receive_rate.reset()
            self._connection_attempt += 1
            self._network_diagnostics = {}
            logger.info("摄像头开始连接；相机状态=%s", self.diagnostic_snapshot())
            capture = None
            try:
                if isinstance(self._index, str):
                    from av.error import HTTPForbiddenError, HTTPUnauthorizedError
                    from sport_vision.camera.network_feed import read_network

                    try:
                        read_network(self)
                    except HTTPUnauthorizedError as error:
                        raise CameraAuthenticationError(
                            "摄像头拒绝账号或密码（401），请修改后重新连接。"
                        ) from error
                    except HTTPForbiddenError as error:
                        raise CameraAuthenticationError(
                            "摄像头拒绝访问（403），请检查账号权限或设备锁定状态后重新连接。"
                        ) from error
                    except RuntimeError:
                        raise
                    except Exception as error:
                        raise RuntimeError(
                            "网络摄像头连接或解码失败，请检查设备和网络。"
                        ) from error
                    if self._stop.is_set():
                        self._stream_failed("摄像头连接已关闭。")
                        return
                    raise RuntimeError("摄像头视频流已断开，请重新测试。")
                capture = open_camera(self._index)
                if not capture.isOpened():
                    raise RuntimeError(
                        "无法打开摄像头，请检查设备编号，或 RTSP 地址、端口、账号密码和网络。"
                    )
                reported_fps = capture.get(cv2.CAP_PROP_FPS)
                if (
                    isinstance(reported_fps, (int, float))
                    and isfinite(reported_fps)
                    and 1 <= reported_fps <= 120
                ):
                    self.fps = float(reported_fps)
                previous = None
                token = uuid4().hex
                sequence = 0
                read_deadline = monotonic() + self._read_grace
                while not self._stop.is_set():
                    ok, frame = capture.read()
                    if not ok:
                        if monotonic() < read_deadline:
                            self._stop.wait(0.05)
                            continue
                        raise RuntimeError("摄像头已断开，或无法读取画面。")
                    if self._read_grace:
                        read_deadline = monotonic() + self._read_grace
                    self.note_received_frame()
                    if previous is None or not np.array_equal(frame, previous):
                        sequence += 1
                        received_at = monotonic()
                        self.latest = CameraFrame(
                            received_at,
                            frame,
                            received_at=received_at,
                            stream_id=token,
                            sequence=sequence,
                        )
                        self.error = ""
                        previous = frame
            except (RuntimeError, cv2.error) as error:
                log = logger.info if self._stop.is_set() else logger.error
                log(
                    "摄像头读取结束（%s）；相机状态=%s\n%s",
                    "主动关闭" if self._stop.is_set() else "异常中断",
                    self.diagnostic_snapshot(),
                    exception_details(error),
                )
                self.error = redact(error)
                self.latest = None
                self._stream_failed(self.error)
                if isinstance(error, CameraAuthenticationError):
                    return
            finally:
                if capture is not None:
                    capture.release()
            if not self._retry or self._stop.wait(1):
                return
            logger.info("摄像头准备重连；相机状态=%s", self.diagnostic_snapshot())


def main(argv=None) -> int:
    """预览或检查摄像头，无需加载人体模型，不保存录像。"""
    from sport_vision.common.ui_text import ChineseArgumentParser
    import sys

    from sport_vision.camera.camera_source import SOURCE_HELP, parse_camera_source

    parser = ChineseArgumentParser(description=main.__doc__)
    parser.add_argument("--camera", type=parse_camera_source, default=0, help=SOURCE_HELP)
    parser.add_argument("--check", action="store_true", help="读取一帧后退出，不打开窗口")
    args = parser.parse_args(argv)
    window = "摄像头预览（Q / Esc：退出）"
    window_open = False
    try:
        with CameraFeed(args.camera) as camera:
            started = monotonic()
            announced = False
            while True:
                latest = camera.latest
                if camera.error:
                    raise RuntimeError(camera.error)
                if latest is not None:
                    if not announced:
                        height, width = latest[1].shape[:2]
                        print(
                            f"连接成功：{camera_label(args.camera)} | {width}x{height}", flush=True
                        )
                        announced = True
                    if args.check:
                        return 0
                    if not window_open:
                        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
                        window_open = True
                    cv2.imshow(window, latest[1])
                if monotonic() - received_time(latest, started) > 10:
                    raise RuntimeError("摄像头画面读取超时，请检查设备和网络。")
                if window_open:
                    if cv2.waitKey(20) & 0xFF in (27, ord("q"), ord("Q")):
                        return 0
                    if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                        return 0
                else:
                    camera._stop.wait(0.02)
    except (ValueError, RuntimeError, OSError, cv2.error) as error:
        print(f"错误：{error}", file=sys.stderr)
        return 1
    finally:
        if window_open:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())
