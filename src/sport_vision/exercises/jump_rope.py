"""用人体起落与过绳证据确认单人单摇计数。"""

from collections import deque
from dataclasses import dataclass
from math import isfinite
from typing import Literal


_POSE_GAP = "跳绳采集画面间隔过长"


@dataclass(frozen=True)
class JumpRopeConfig:
    """高度使用人体尺度归一化，时间使用采集时间。"""

    takeoff_foot_height: float = 0.018
    landing_foot_height: float = 0.008
    min_hip_rise: float = 0.008
    min_airborne_ms: int = 35
    max_airborne_ms: int = 350
    max_pose_gap_ms: int = 85
    min_rope_confidence: float = 0.65
    duplicate_passage_ms: int = 36

    def __post_init__(self) -> None:
        heights = (self.landing_foot_height, self.takeoff_foot_height, self.min_hip_rise)
        times = (self.min_airborne_ms, self.max_airborne_ms, self.max_pose_gap_ms)
        if (
            not all(isfinite(height) for height in heights)
            or not 0 <= self.landing_foot_height < self.takeoff_foot_height
            or self.min_hip_rise <= 0
            or any(type(value) is not int or value <= 0 for value in times)
            or self.max_airborne_ms < self.min_airborne_ms
            or not 0 < self.min_rope_confidence <= 1
            or type(self.duplicate_passage_ms) is not int
            or self.duplicate_passage_ms < 0
        ):
            raise ValueError("跳绳判定参数无效。")


@dataclass(frozen=True)
class JumpRopePose:
    """向上为正的髋部和双脚中较低一只脚的高度，缺失时传入 None。"""

    timestamp_ms: int
    hip_height: float | None
    foot_height: float | None


@dataclass(frozen=True)
class RopePassage:
    """绳迹经过脚下的采集时刻与可信度。"""

    timestamp_ms: int
    confidence: float = 1.0


@dataclass(frozen=True)
class JumpRopeEvent:
    takeoff_ms: int
    landing_ms: int | None
    passage_ms: int | None
    status: Literal["confirmed", "review"]
    reason: str = ""


@dataclass(frozen=True)
class JumpRopeResult:
    count: int
    candidate_count: int
    review_count: int
    events: tuple[JumpRopeEvent, ...]
    review_reasons: tuple[str, ...]


@dataclass
class _Flight:
    takeoff_ms: int
    match_after_ms: int
    ground_hip: float
    peak_hip: float


class JumpRopeCounter:
    """按两个观测支路共同已覆盖的时间推进计数。

    单个支路的时间戳递增，两个支路可依任意先后提交。advance 的参数
    包含该时刻，代表两个支路之后都不会再发布这个时刻及之前的观测。
    finish 的截止时刻不参加计分，之后的短暂观测可补齐截止前的动作。
    """

    def __init__(self, config: JumpRopeConfig | None = None) -> None:
        self.config = config or JumpRopeConfig()
        self._poses: deque[JumpRopePose] = deque()
        self._ropes: deque[RopePassage] = deque()
        self._pose_submitted_at: int | None = None
        self._rope_submitted_at: int | None = None
        self._watermark: int | None = None
        self._cutoff_ms: int | None = None
        self._last_observed_at: int | None = None
        self._previous_foot: tuple[int, float] | None = None
        self._ground_hip: float | None = None
        self._flight: _Flight | None = None
        self._events: list[JumpRopeEvent] = []
        self._review_reasons: dict[str, None] = {}

    @property
    def result(self) -> JumpRopeResult:
        count = sum(event.status == "confirmed" for event in self._events)
        return JumpRopeResult(
            count=count,
            candidate_count=sum(event.landing_ms is not None for event in self._events),
            review_count=len(self._events) - count,
            events=tuple(self._events),
            review_reasons=tuple(self._review_reasons),
        )

    def report_issue(self, reason: str) -> None:
        """记录采集端确认的缺口或其他整轮问题。"""
        self._require_open()
        reason = reason.strip()
        if reason:
            self._review_reasons.setdefault(reason, None)

    def observe_pose(self, sample: JumpRopePose) -> None:
        self._check_observation(sample.timestamp_ms, self._pose_submitted_at)
        self._poses.append(sample)
        self._pose_submitted_at = sample.timestamp_ms

    def observe_rope(self, passage: RopePassage) -> None:
        self._check_observation(passage.timestamp_ms, self._rope_submitted_at)
        if not 0 <= passage.confidence <= 1:
            raise ValueError("过绳可信度必须在零到一之间。")
        self._ropes.append(passage)
        self._rope_submitted_at = passage.timestamp_ms

    def advance(self, watermark_ms: int) -> JumpRopeResult:
        self._require_open()
        self._check_timestamp(watermark_ms)
        if self._watermark is not None and watermark_ms < self._watermark:
            raise ValueError("跳绳处理时间不能回退。")
        self._drain_poses(watermark_ms)
        self._check_trailing_gap(watermark_ms)
        self._discard_expired_passages(watermark_ms)
        self._watermark = watermark_ms
        return self.result

    def finish(self, cutoff_ms: int) -> JumpRopeResult:
        """确认截止前过脚的动作，可使用截止后的落地观测。"""
        self._check_timestamp(cutoff_ms)
        if self._cutoff_ms == cutoff_ms:
            return self.result
        self._require_open()
        if cutoff_ms < 0 or (self._watermark is not None and cutoff_ms <= self._watermark):
            raise ValueError("跳绳截止时间必须晚于已推进的计分时间。")
        self._cutoff_ms = cutoff_ms
        self._drain_poses(cutoff_ms + self.config.max_airborne_ms)
        self._check_trailing_gap(cutoff_ms - 1)
        self._interrupt_flight("结束附近的跳跃缺少完整落地画面")
        self._poses.clear()
        self._ropes.clear()
        return self.result

    @staticmethod
    def _check_timestamp(timestamp_ms: int) -> None:
        if type(timestamp_ms) is not int:
            raise ValueError("跳绳时间戳必须是整数毫秒。")

    def _require_open(self) -> None:
        if self._cutoff_ms is not None:
            raise RuntimeError("本轮跳绳计数已结束。")

    def _check_observation(self, timestamp_ms: int, last_submitted_at: int | None) -> None:
        self._require_open()
        self._check_timestamp(timestamp_ms)
        if (last_submitted_at is not None and timestamp_ms <= last_submitted_at) or (
            self._watermark is not None and timestamp_ms <= self._watermark
        ):
            raise ValueError("跳绳观测时间必须晚于该支路和已推进的时间。")

    def _drain_poses(self, until_ms: int) -> None:
        while self._poses and self._poses[0].timestamp_ms <= until_ms:
            self._consume_pose(self._poses.popleft())

    def _check_trailing_gap(self, until_ms: int) -> None:
        last_ms = max(0, self._last_observed_at or 0)
        if until_ms - last_ms > self.config.max_pose_gap_ms:
            self._lose_pose(_POSE_GAP, last_ms, until_ms)

    def _lose_pose(self, reason: str, from_ms: int, until_ms: int) -> None:
        self._interrupt_flight(reason)
        self._ground_hip = None
        self._previous_foot = None
        if until_ms > 0 and (self._cutoff_ms is None or from_ms < self._cutoff_ms):
            self._review_reasons.setdefault(reason, None)

    def _interrupt_flight(self, reason: str) -> None:
        if self._flight is not None and self._flight.takeoff_ms >= 0:
            self._add_review(self._flight, None, None, reason)
        self._flight = None

    def _consume_pose(self, sample: JumpRopePose) -> None:
        timestamp_ms = sample.timestamp_ms
        last_ms = self._last_observed_at or 0
        self._last_observed_at = timestamp_ms
        if timestamp_ms - last_ms > self.config.max_pose_gap_ms:
            self._lose_pose(_POSE_GAP, last_ms, timestamp_ms)

        hip, foot = sample.hip_height, sample.foot_height
        if hip is None or foot is None or not (isfinite(hip) and isfinite(foot)):
            self._lose_pose("跳绳时人体关键点不可用", timestamp_ms, timestamp_ms + 1)
            return

        previous_foot = self._previous_foot
        if foot <= self.config.landing_foot_height:
            if self._flight is not None and previous_foot is not None:
                landing_ms = self._threshold_time(
                    previous_foot, timestamp_ms, foot, self.config.landing_foot_height
                )
                self._land(self._flight, landing_ms, timestamp_ms)
            self._flight = None
            self._ground_hip = hip
        elif self._flight is not None:
            self._flight.peak_hip = max(self._flight.peak_hip, hip)
        elif (
            previous_foot is not None
            and self._ground_hip is not None
            and foot >= self.config.takeoff_foot_height
        ):
            takeoff_ms = self._threshold_time(
                previous_foot, timestamp_ms, foot, self.config.takeoff_foot_height
            )
            if self._cutoff_ms is None or takeoff_ms < self._cutoff_ms:
                self._flight = _Flight(takeoff_ms, previous_foot[0], self._ground_hip, hip)

        self._previous_foot = (timestamp_ms, foot)

    @staticmethod
    def _threshold_time(
        previous: tuple[int, float], timestamp_ms: int, height: float, threshold: float
    ) -> int:
        previous_at, previous_height = previous
        if previous_height != height:
            fraction = (threshold - previous_height) / (height - previous_height)
            if 0 <= fraction <= 1:
                return round(previous_at + fraction * (timestamp_ms - previous_at))
        return timestamp_ms

    def _land(self, flight: _Flight, landing_ms: int, sampled_at: int) -> None:
        airborne_ms = landing_ms - flight.takeoff_ms
        if (
            flight.takeoff_ms < 0
            or not self.config.min_airborne_ms <= airborne_ms <= self.config.max_airborne_ms
            or flight.peak_hip - flight.ground_hip < self.config.min_hip_rise
        ):
            return

        passages = self._take_passages(flight.match_after_ms, sampled_at)
        strong = [p for p in passages if p.confidence >= self.config.min_rope_confidence]
        if (
            strong
            and strong[-1].timestamp_ms - strong[0].timestamp_ms > self.config.duplicate_passage_ms
        ):
            self._add_review(flight, landing_ms, None, "一次跳跃出现多个过绳信号")
            return

        during_flight = [p for p in strong if flight.takeoff_ms <= p.timestamp_ms <= landing_ms]
        cutoff_ms = self._cutoff_ms
        eligible = [p for p in during_flight if cutoff_ms is None or p.timestamp_ms < cutoff_ms]
        if eligible:
            passage = max(eligible, key=lambda p: p.confidence)
            self._events.append(
                JumpRopeEvent(flight.takeoff_ms, landing_ms, passage.timestamp_ms, "confirmed")
            )
        elif during_flight:
            self._add_review(flight, landing_ms, None, "过绳时刻已到计分截止")
        elif strong:
            passage = max(strong, key=lambda p: p.confidence)
            self._add_review(flight, landing_ms, passage.timestamp_ms, "过绳与起落的先后不清楚")
        elif passages:
            passage = max(passages, key=lambda p: p.confidence)
            self._add_review(flight, landing_ms, passage.timestamp_ms, "过绳画面不清楚")
        else:
            self._add_review(flight, landing_ms, None, "未看到绳子过脚")

    def _take_passages(self, after_ms: int, through_ms: int) -> list[RopePassage]:
        passages = []
        while self._ropes and self._ropes[0].timestamp_ms <= through_ms:
            passage = self._ropes.popleft()
            if passage.timestamp_ms > after_ms:
                passages.append(passage)
        return passages

    def _discard_expired_passages(self, watermark_ms: int) -> None:
        if self._flight is not None:
            through_ms = self._flight.match_after_ms
        elif self._previous_foot is not None:
            through_ms = self._previous_foot[0]
        else:
            through_ms = watermark_ms
        while self._ropes and self._ropes[0].timestamp_ms <= through_ms:
            self._ropes.popleft()

    def _add_review(
        self, flight: _Flight, landing_ms: int | None, passage_ms: int | None, reason: str
    ) -> None:
        self._events.append(
            JumpRopeEvent(flight.takeoff_ms, landing_ms, passage_ms, "review", reason)
        )
        self._review_reasons.setdefault(reason, None)
