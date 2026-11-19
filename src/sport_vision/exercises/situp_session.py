"""Run a timed sit-up attempt using timestamps supplied by the camera loop."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import ceil
from typing import Literal

from sport_vision.exercises.situp_counter import CountResult, Landmark, SitUpCounter


@dataclass(frozen=True)
class SessionResult:
    phase: Literal["idle", "prep", "waiting", "running", "finished"]
    remaining_seconds: int
    result: CountResult
    review_reasons: tuple[str, ...] = ()
    end_reason: str = ""
    elapsed_seconds: float = 0.0
    test_started: bool = False


class SitUpSession:
    def __init__(
        self, prep_seconds: int = 5, test_seconds: int = 60, *, counter_factory=SitUpCounter
    ) -> None:
        if prep_seconds < 0 or test_seconds <= 0:
            raise ValueError("准备时间不能为负数，测试时间必须为正数。")
        self._prep_seconds = prep_seconds
        self._test_seconds = test_seconds
        self._starts_at: float | None = None
        self._finished = False
        self._counter_factory = counter_factory
        self._counter = counter_factory()
        self._result = CountResult(0, "等待躺下")
        self._last_frame_ms = -1
        self._reviews: list[str] = []
        self._end_reason = ""
        self._finished_at: float | None = None

    def start(self, now: float) -> bool:
        if self.snapshot(now).phase in ("prep", "running"):
            return False
        self._starts_at = now + self._prep_seconds
        self._finished = False
        self._counter = self._counter_factory()
        self._result = CountResult(0, "等待躺下")
        self._last_frame_ms = -1
        self._reviews = []
        self._end_reason = ""
        self._finished_at = None
        return True

    @property
    def low_anchor(self) -> tuple[Landmark, ...] | None:
        return getattr(self._counter, "low_anchor", None)

    def review(self, reason: str) -> None:
        if reason and not self._finished and reason not in self._reviews:
            self._reviews.append(reason)

    def update(
        self,
        landmarks: Sequence[Landmark] | None,
        captured_at: float,
        *,
        identity_uncertain: bool = False,
    ) -> SessionResult:
        """Submit a frame before taking the next wall-clock snapshot."""
        state = self.snapshot(captured_at)
        if state.phase != "running" or self._starts_at is None:
            return state

        frame_ms = round((captured_at - self._starts_at) * 1000)
        if frame_ms > self._last_frame_ms:
            if self._last_frame_ms < 0 and frame_ms > self._counter.max_gap_ms:
                self.review("开测初期缺少摄像头画面")
            if identity_uncertain:
                # 废弃未确认动作及其姿态参考，保留已确认次数和原计时。
                self._counter = self._counter_factory()
                self._counter.count = self._result.count
            if identity_uncertain and landmarks is None:
                self._result = CountResult(self._counter.count, "请回到原位躺稳后继续")
            else:
                self._result = self._counter.update(landmarks, frame_ms)
            self._last_frame_ms = frame_ms
            self.review(self._result.issue)
        return self.snapshot(captured_at)

    def finish(self, reason: str = "early_stop", now: float | None = None) -> None:
        """Freeze the confirmed score, including when the camera fails."""
        if self._starts_at is not None and not self._finished:
            self._finished = True
            self._end_reason = reason
            self._finished_at = (
                now if now is not None else self._starts_at + max(0, self._last_frame_ms) / 1000
            )

    def start_ready(self, now: float, landmarks: Sequence[Landmark]) -> None:
        """Begin immediately after a separate station readiness check."""
        if self._prep_seconds != 0 or not self.start(now):
            raise ValueError("就位开测需要当前测试未开始，且未在倒计时中。")
        self._result = self._counter.arm_confirmed_down(landmarks)

    def refresh_prestart_reference(self, landmarks: Sequence[Landmark], captured_at: float) -> None:
        """倒数时只刷新参考，避免把起点前的起身拼成正式动作。"""
        if (
            self._starts_at is None
            or self._finished
            or captured_at > self._starts_at
            or self._last_frame_ms >= 0
        ):
            raise ValueError("只能在同步起点前刷新动作参考。")
        self._result = self._counter.arm_confirmed_down(landmarks)

    def snapshot(self, now: float, *, finalize: bool = True) -> SessionResult:
        """Advance the clock, marking missing deadline coverage for review.

        A live UI can use finalize=False while waiting for the next capture,
        so inference latency cannot freeze out a pre-deadline frame.
        """
        if self._starts_at is None:
            return SessionResult("idle", self._test_seconds, self._result)
        deadline = self._starts_at + self._test_seconds
        if finalize and not self._finished and now >= deadline:
            last_at = self._starts_at + self._last_frame_ms / 1000
            if self._last_frame_ms < 0 or deadline - last_at > self._counter.max_gap_ms / 1000:
                self.review("临近截止时间时缺少摄像头画面")
            self.finish("completed", deadline)
        observed_until = self._finished_at if self._finished else now
        elapsed = min(self._test_seconds, max(0, observed_until - self._starts_at))
        if self._finished:
            return SessionResult(
                "finished",
                0,
                self._result,
                tuple(self._reviews),
                self._end_reason,
                elapsed,
                test_started=self._finished_at >= self._starts_at,
            )
        if now < self._starts_at:
            return SessionResult("prep", ceil(self._starts_at - now), self._result)
        return SessionResult(
            "running",
            max(0, ceil(deadline - now)),
            self._result,
            tuple(self._reviews),
            elapsed_seconds=elapsed,
            test_started=True,
        )
