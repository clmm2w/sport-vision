"""基于真实事件和单调时钟的短窗口帧率，不以标称码流帧率代替。"""

from collections import deque
from threading import Lock
from time import monotonic


class FrameRate:
    def __init__(self, *, window: float = 2.0, stale_after: float = 1.0) -> None:
        self.window, self.stale_after = window, stale_after
        self._times: deque[float] = deque(maxlen=1000)
        self._lock = Lock()

    def record(self, now: float | None = None) -> None:
        now = monotonic() if now is None else now
        with self._lock:
            if self._times and now < self._times[-1]:
                self._times.clear()
            self._times.append(now)
            self._prune(now)

    def reset(self) -> None:
        with self._lock:
            self._times.clear()

    def _prune(self, now: float) -> None:
        while self._times and self._times[0] < now - self.window:
            self._times.popleft()

    def value(self, now: float | None = None) -> float:
        now = monotonic() if now is None else now
        with self._lock:
            self._prune(now)
            if len(self._times) < 2 or now - self._times[-1] > self.stale_after:
                return 0.0
            interval = now - self._times[0]
            return (len(self._times) - 1) / interval if interval > 0 else 0.0
