"""Optional local MP4 recording for a live attempt."""

from datetime import datetime
from math import isfinite
import os
from pathlib import Path
import sys
from collections import deque
from threading import Condition, Thread
from uuid import uuid4

import cv2


class AttemptVideo:
    FPS = 20

    def __init__(self, directory: Path | None, *, fps=20, writer_factory=None) -> None:
        if not isfinite(fps) or not 1 <= fps <= 120:
            raise ValueError("录像帧率必须在 1 到 120 之间。")
        self.FPS = fps
        self._writer_factory = writer_factory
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
            frame = frame[: size[1], : size[0]]
            if self._writer is None:
                self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
                stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
                path = self.directory / f"{label}-{stamp}-{uuid4().hex[:8]}.mp4"
                descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                os.close(descriptor)
                self._path = path
                self.last_path = path
                self._writer = (
                    self._writer_factory(path, self.FPS, size)
                    if self._writer_factory
                    else cv2.VideoWriter(
                        str(path),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        self.FPS,
                        size,
                    )
                )
                if not self._writer.isOpened():
                    raise OSError("无法打开 MP4 编码器。")
                self._writer.write(frame)
                self._next_at = captured_at + 1 / self.FPS
                self._pending_frame = False
            else:
                if frame.shape != self._previous.shape:
                    raise ValueError("录像期间摄像头画面尺寸发生变化。")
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
        print(f"录像已停止：{message}", file=sys.stderr, flush=True)

    @staticmethod
    def _validate_video(path: Path) -> None:
        """Check the saved MP4's first and last frame after closing its encoder."""
        if path.stat().st_size == 0:
            raise OSError("录制的 MP4 文件为空。")
        capture = cv2.VideoCapture(str(path))
        try:
            if not capture.isOpened() or not capture.read()[0]:
                raise OSError("无法解码录制的 MP4 文件。")
            frames = capture.get(cv2.CAP_PROP_FRAME_COUNT)
            if not isfinite(frames) or frames < 1:
                raise OSError("无法读取所录 MP4 的帧数。")
            if frames > 1:
                if (
                    not capture.set(cv2.CAP_PROP_POS_FRAMES, round(frames) - 1)
                    or not capture.read()[0]
                ):
                    raise OSError("无法解码所录 MP4 的最后一帧。")
        finally:
            capture.release()

    def _close(self) -> None:
        if self._writer is not None:
            writer = self._writer
            self._writer = None
            try:
                writer.release()
            except (OSError, cv2.error) as error:
                self._fail(f"无法关闭 MP4 编码器：{error}")
        if self._path is not None:
            try:
                if self._previous is None:
                    self._path.unlink(missing_ok=True)
                else:
                    try:
                        self._validate_video(self._path)
                    except (OSError, ValueError, cv2.error) as error:
                        self._fail(f"录像校验失败：{error}")
                        # Empty files are artifacts created exclusively by this
                        # attempt. Keep nonempty partial files for investigation.
                        if self._path.exists() and self._path.stat().st_size == 0:
                            self._path.unlink()
                    if self._failed:
                        if self._path.exists():
                            print(f"部分录像已保留：{self._path.resolve()}", flush=True)
                    else:
                        self.last_saved_path = self._path
                        print(f"录像已保存：{self._path.resolve()}", flush=True)
            except (OSError, cv2.error) as error:
                self._fail(f"录像清理失败：{error}")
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


class AsyncAttemptVideo:
    """Encode off the GUI thread, with a bounded queue and explicit final drain."""

    def __init__(self, directory):
        from sport_vision.media.video_encoder import VideoEncoder

        self._video = AttemptVideo(directory, fps=50, writer_factory=VideoEncoder)
        self._condition = Condition()
        self._queue = deque()
        self._thread = None
        self._closing = False
        self.dropped_frames = 0

    def set_fps(self, fps):
        if (
            self._thread is None
            and isinstance(fps, (int, float))
            and isfinite(fps)
            and 1 <= fps <= 120
        ):
            self._video.FPS = float(fps)

    def __getattr__(self, name):
        return getattr(self._video, name)

    def write(self, frame, captured_at, label="situps"):
        if self._video.directory is None:
            return
        packet = (frame.copy(), captured_at, label)
        with self._condition:
            if self._thread is None:
                self._closing = False
                self.dropped_frames = 0
                self._thread = Thread(target=self._run, daemon=True)
                self._thread.start()
            limit = max(2, min(32, (64 * 1024 * 1024) // frame.nbytes))
            if len(self._queue) >= limit:
                # Retain the oldest queued timestamp and the newest capture.
                del self._queue[1]
                self.dropped_frames += 1
            self._queue.append(packet)
            self._condition.notify()

    def _run(self):
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._queue or self._closing)
                if not self._queue:
                    break
                packet = self._queue.popleft()
            try:
                self._video.write(*packet)
            except Exception as error:
                self._video._fail(f"后台录像写入失败：{error}")
        self._video.finish()

    def finish(self):
        with self._condition:
            self._closing = True
            self._condition.notify()
            thread = self._thread
        if thread is not None:
            thread.join()
            self._thread = None
            if self.dropped_frames:
                print(
                    f"录像编码负载较高，已跳过 {self.dropped_frames} 张待编码画面；请检查录像流畅度。",
                    file=sys.stderr,
                    flush=True,
                )
