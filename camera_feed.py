"""Read live camera frames independently of scoring and GUI updates."""

from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
from threading import Event, Thread
from time import monotonic

import cv2
import numpy as np


CAMERA_LOCK_DIRECTORY = Path.home() / ".cache" / "sport-vision" / "camera-locks"


@contextmanager
def reserve_camera(index: int):
    """Reserve a camera number across this user's processes and data folders.

    Lock files deliberately remain in place: deleting one while another
    process is waiting could give two processes locks on different inodes.
    """
    if type(index) is not int or index < 0:
        raise ValueError("Camera index must be a non-negative integer.")
    CAMERA_LOCK_DIRECTORY.mkdir(parents=True, mode=0o700, exist_ok=True)
    descriptor = os.open(CAMERA_LOCK_DIRECTORY / f"camera-{index}.lock",
                         os.O_CREAT | os.O_RDWR, 0o600)
    with os.fdopen(descriptor, "ab") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"Camera {index} is already in use by another test or calibration.") from error
        yield


class CameraFeed:
    """Keep GUI and the frame watchdog responsive even if a camera read stalls."""

    def __init__(self, index: int, retry: bool = False) -> None:
        self.latest = None
        self.error = ""
        self._index = index
        self._retry = retry
        self._stop = Event()
        self._reservation = None
        self._thread = Thread(target=self._run, daemon=True)

    def __enter__(self):
        if self._reservation is not None:
            raise ValueError(f"Camera {self._index} is already open in this feed.")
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

    def _read(self) -> None:
        while not self._stop.is_set():
            capture = None
            try:
                capture = cv2.VideoCapture(self._index)
                if not capture.isOpened():
                    raise RuntimeError("Cannot open camera. Check permissions and camera index.")
                previous = None
                while not self._stop.is_set():
                    ok, frame = capture.read()
                    if not ok:
                        raise RuntimeError("Camera disconnected or could not read a frame.")
                    if previous is None or not np.array_equal(frame, previous):
                        self.latest = (monotonic(), frame)
                        self.error = ""
                        previous = frame
            except (RuntimeError, cv2.error) as error:
                self.error = str(error)
                self.latest = None
            finally:
                if capture is not None:
                    capture.release()
            if not self._retry or self._stop.wait(1):
                return

