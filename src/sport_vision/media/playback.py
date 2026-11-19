"""使用真实视频时间戳定位的有界内存播放器，不依赖 Qt。"""

from collections import deque
from math import floor, isfinite
from pathlib import Path
from typing import Any, Iterator

import av
import numpy as np


VideoFrame = tuple[float, np.ndarray]


class VideoPlayback:
    """一个实例由单个解码线程拥有；返回图像为 BGR 格式。"""

    def __init__(self, path: Path, *, cache_size: int = 8) -> None:
        if cache_size < 2:
            raise ValueError("录像回放缓存至少需要两帧。")
        self.path = Path(path)
        try:
            self._container = av.open(str(self.path))
        except (av.FFmpegError, OSError) as error:
            raise ValueError("无法打开录像，请检查文件是否完整。") from error
        self._closed = False
        if not self._container.streams.video:
            self.close()
            raise ValueError("文件中没有可回看的视频画面。")
        self._stream = self._container.streams.video[0]
        self._origin = float((self._stream.start_time or 0) * self._stream.time_base)
        duration = (
            float(self._stream.duration * self._stream.time_base)
            if self._stream.duration is not None
            else float(self._container.duration or 0) / av.time_base
        )
        self.metadata: dict[str, Any] = {
            "duration": max(0.0, duration),
            "width": self._stream.codec_context.width,
            "height": self._stream.codec_context.height,
        }
        self._cache: deque[VideoFrame] = deque(maxlen=cache_size)
        self._position = -1
        self._pending: VideoFrame | None = None
        self._frames: Iterator[av.VideoFrame] = iter(self._container.decode(self._stream))

    def __enter__(self) -> "VideoPlayback":
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()

    def _check_open(self) -> None:
        if self._closed:
            raise ValueError("录像回放已经关闭。")

    def _decode(self) -> VideoFrame | None:
        for frame in self._frames:
            if frame.pts is None or frame.time_base is None:
                continue
            timestamp = float(frame.pts * frame.time_base) - self._origin
            return max(0.0, timestamp), frame.to_ndarray(format="bgr24")
        return None

    def _append(self, frame: VideoFrame) -> VideoFrame:
        self._cache.append(frame)
        self._position = len(self._cache) - 1
        return frame

    def next_frame(self) -> VideoFrame | None:
        self._check_open()
        if self._position + 1 < len(self._cache):
            self._position += 1
            return self._cache[self._position]
        if self._pending is not None:
            frame, self._pending = self._pending, None
        else:
            frame = self._decode()
        return self._append(frame) if frame is not None else None

    def seek(self, seconds: float) -> VideoFrame:
        """返回目标时刻正在显示的一帧，目标早于首帧时返回首帧。"""
        self._check_open()
        if not isfinite(seconds):
            raise ValueError("回放位置必须是有限秒数。")
        seconds = max(0.0, seconds)
        offset = max(0, floor((seconds + self._origin) / float(self._stream.time_base)))
        self._container.seek(offset, backward=True, any_frame=False, stream=self._stream)
        self._frames = iter(self._container.decode(self._stream))
        self._cache.clear()
        self._position = -1
        self._pending = None
        last: VideoFrame | None = None
        while (frame := self._decode()) is not None:
            if frame[0] > seconds and last is not None:
                self._pending = frame
                break
            last = self._append(frame)
            if frame[0] > seconds:
                break
        if last is None:
            raise ValueError("录像中没有可解码的视频帧。")
        return last

    def previous_frame(self) -> VideoFrame | None:
        self._check_open()
        if self._position > 0:
            self._position -= 1
            return self._cache[self._position]
        if self._position < 0:
            return None
        current = self._cache[self._position]
        if current[0] <= 0:
            return None
        # Use a fraction of one timestamp tick, never a guessed frame duration.
        previous = self.seek(max(0.0, current[0] - float(self._stream.time_base) / 2))
        return previous if previous[0] < current[0] else None

    def close(self) -> None:
        if not self._closed:
            self._container.close()
            self._closed = True
        if hasattr(self, "_cache"):
            self._cache.clear()
        self._pending = None
