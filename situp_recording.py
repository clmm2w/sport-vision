"""Optional local MP4 recording for a live attempt."""

from datetime import datetime
from math import isfinite
import os
from pathlib import Path
import sys
from uuid import uuid4

import cv2


class AttemptVideo:
    FPS = 20

    def __init__(self, directory: Path | None) -> None:
        self.directory = directory
        self._writer = None
        self._path = None
        self._previous = None
        self._next_at = 0.0
        self._pending_frame = False
        self._failed = False
        self._finished = True
        self.error = ""
        self.last_path: Path | None = None
        self.last_saved_path: Path | None = None

    def write(self, frame, captured_at: float, label: str = "situps") -> None:
        """Save a timestamped frame without making scoring depend on the encoder."""
        if self.directory is None:
            return
        if self._finished:
            self._finished = False
            self._failed = False
            self.error = ""
            self.last_path = None
            self.last_saved_path = None
        if self._failed:
            return
        try:
            height, width = frame.shape[:2]
            size = (width - width % 2, height - height % 2)
            frame = frame[:size[1], :size[0]]
            if self._writer is None:
                self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
                stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
                path = self.directory / f"{label}-{stamp}-{uuid4().hex[:8]}.mp4"
                descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                os.close(descriptor)
                self._path = path
                self.last_path = path
                self._writer = cv2.VideoWriter(
                    str(path), cv2.VideoWriter_fourcc(*"mp4v"), self.FPS, size,
                )
                if not self._writer.isOpened():
                    raise OSError("Could not open the MP4 encoder.")
                self._writer.write(frame)
                self._next_at = captured_at + 1 / self.FPS
                self._pending_frame = False
            else:
                if frame.shape != self._previous.shape:
                    raise ValueError("Camera frame size changed during recording.")
                # Keep playback close to real time without extending a stalled frame indefinitely.
                self._next_at = max(self._next_at, captured_at - 0.5)
                # Fill slots before this capture with the previous frame. At an
                # exact frame boundary the current capture belongs in that slot.
                tolerance = 1e-7
                while self._next_at < captured_at - tolerance:
                    self._writer.write(self._previous)
                    self._next_at += 1 / self.FPS
                self._pending_frame = True
                if self._next_at <= captured_at + tolerance:
                    self._writer.write(frame)
                    self._next_at += 1 / self.FPS
                    self._pending_frame = False
            self._previous = frame.copy()
        except (OSError, ValueError, cv2.error) as error:
            self._fail(str(error))
            self._close()

    def _fail(self, message: str) -> None:
        self._failed = True
        self.error = message if not self.error else f"{self.error}; {message}"
        print(f"Recording stopped: {message}", file=sys.stderr, flush=True)

    @staticmethod
    def _validate_video(path: Path) -> None:
        """Check the saved MP4's first and last frame after closing its encoder."""
        if path.stat().st_size == 0:
            raise OSError("Recorded MP4 is empty.")
        capture = cv2.VideoCapture(str(path))
        try:
            if not capture.isOpened() or not capture.read()[0]:
                raise OSError("Recorded MP4 cannot be decoded.")
            frames = capture.get(cv2.CAP_PROP_FRAME_COUNT)
            if not isfinite(frames) or frames < 1:
                raise OSError("Recorded MP4 has no readable frame count.")
            if frames > 1:
                if not capture.set(cv2.CAP_PROP_POS_FRAMES, round(frames) - 1) or not capture.read()[0]:
                    raise OSError("Recorded MP4's final frame cannot be decoded.")
        finally:
            capture.release()

    def _close(self) -> None:
        if self._writer is not None:
            writer = self._writer
            self._writer = None
            try:
                writer.release()
            except (OSError, cv2.error) as error:
                self._fail(f"Could not close the MP4 encoder: {error}")
        if self._path is not None:
            try:
                if self._previous is None:
                    self._path.unlink(missing_ok=True)
                else:
                    try:
                        self._validate_video(self._path)
                    except (OSError, ValueError, cv2.error) as error:
                        self._fail(f"Recording validation failed: {error}")
                        # Empty files are artifacts created exclusively by this
                        # attempt. Keep nonempty partial files for investigation.
                        if self._path.exists() and self._path.stat().st_size == 0:
                            self._path.unlink()
                    if self._failed:
                        if self._path.exists():
                            print(f"Partial recording: {self._path.resolve()}", flush=True)
                    else:
                        self.last_saved_path = self._path
                        print(f"Recording saved: {self._path.resolve()}", flush=True)
            except (OSError, cv2.error) as error:
                self._fail(f"Recording cleanup failed: {error}")
        self._path = None
        self._previous = None
        self._pending_frame = False

    def finish(self) -> None:
        if self._finished:
            return
        # The last capture can fall between output slots. Keep it visible in
        # the saved review, including a count confirmed in the final frame.
        if self._writer is not None and self._pending_frame and not self._failed:
            try:
                self._writer.write(self._previous)
            except (OSError, cv2.error) as error:
                self._fail(str(error))
        self._close()
        self._finished = True
