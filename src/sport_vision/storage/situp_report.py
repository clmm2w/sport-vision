"""Compact, reviewable diagnostics for a sit-up video; never store pose data."""

from dataclasses import dataclass
import json
from pathlib import Path

from sport_vision.common.local_artifacts import atomic_text_output
from sport_vision.exercises.situp_counter import CountResult


FORM_CUES = frozenset(
    {
        "请将双手保持在头部旁",
        "请保持屈膝",
        "请保持脚踝不动",
        "请将髋部保持在垫子上",
    }
)


@dataclass
class _Interval:
    reason: str
    start_ms: int
    end_ms: int
    frames: int = 1

    def to_dict(self) -> dict:
        return {
            "reason": self.reason,
            "start_seconds": self.start_ms / 1000,
            "end_seconds": self.end_ms / 1000,
            "frames": self.frames,
        }


class SitUpReport:
    """Collect sampled anomaly spans and confirmed rep times, not violations.

    An interval covers the first through last consecutive observed frame with
    the same cue. Its endpoints are video timestamps, not an estimate of the
    unobserved time between samples. Several cues can overlap.
    """

    def __init__(self, source: str) -> None:
        self.source = str(source)
        self.count = 0
        self.frames = 0
        self.multiple_people_frames = 0
        self.tracking_lost_frames = 0
        self.frame_gap_events = 0
        self._first_ms: int | None = None
        self._last_ms: int | None = None
        self._repetitions: list[dict] = []
        self._intervals: list[_Interval] = []
        self._active: dict[str, _Interval] = {}

    def observe(self, timestamp_ms: int, result: CountResult, *, people: int) -> None:
        if isinstance(timestamp_ms, bool) or not isinstance(timestamp_ms, int) or timestamp_ms < 0:
            raise ValueError("报告时间戳必须为非负整数毫秒。")
        if self._last_ms is not None and timestamp_ms <= self._last_ms:
            raise ValueError("报告时间戳必须严格递增。")
        if isinstance(people, bool) or not isinstance(people, int) or people < 0:
            raise ValueError("人数必须为非负整数。")
        if (
            isinstance(result.count, bool)
            or not isinstance(result.count, int)
            or result.count < self.count
        ):
            raise ValueError("已确认次数必须为整数且不能递减。")

        reasons = set()
        issue = getattr(result, "issue", "")
        if people > 1:
            self.multiple_people_frames += 1
            reasons.add("检测到多人")
        elif result.phase == "关键点不足，跟踪丢失" or issue == "关键点不足，跟踪丢失":
            self.tracking_lost_frames += 1
            reasons.add("缺少必要的人体关键点")
        if result.phase in FORM_CUES:
            reasons.add(result.phase)
        # Tracking loss is normalized above, and is expected when the caller
        # intentionally submits no landmarks for an ambiguous multi-person frame.
        if issue and issue != "关键点不足，跟踪丢失":
            reasons.add(issue)
        if issue == "画面间隔过长" or result.phase == "画面间隔过长":
            self.frame_gap_events += 1
            reasons.add("画面间隔过长")

        self._active = {reason: span for reason, span in self._active.items() if reason in reasons}
        for reason in sorted(reasons):
            if reason in self._active:
                span = self._active[reason]
                span.end_ms = timestamp_ms
                span.frames += 1
            else:
                span = _Interval(reason, timestamp_ms, timestamp_ms)
                self._intervals.append(span)
                self._active[reason] = span

        for count in range(self.count + 1, result.count + 1):
            self._repetitions.append({"count": count, "timestamp_seconds": timestamp_ms / 1000})
        self.count = result.count
        self.frames += 1
        if self._first_ms is None:
            self._first_ms = timestamp_ms
        self._last_ms = timestamp_ms

    def to_dict(self, *, stopped_early: bool = False) -> dict:
        return {
            "schema_version": 1,
            "source": self.source,
            "status": "stopped_early"
            if stopped_early
            else ("needs_review" if self._intervals else "finished"),
            "needs_review": bool(self._intervals),
            "interpretation": (
                "复核提示来自已观察画面，不能视为已确认的违规或无效动作次数。"
                "区间起止时间为首次和末次观察到的视频时间戳。"
                "已确认次数不代表计数准确率已达标。"
            ),
            "summary": {
                "count": self.count,
                "frames": self.frames,
                "first_timestamp_seconds": None
                if self._first_ms is None
                else self._first_ms / 1000,
                "last_timestamp_seconds": None if self._last_ms is None else self._last_ms / 1000,
                "multiple_people_frames": self.multiple_people_frames,
                "tracking_lost_frames": self.tracking_lost_frames,
                "frame_gap_events": self.frame_gap_events,
            },
            "repetitions": [dict(rep) for rep in self._repetitions],
            "review_intervals": [span.to_dict() for span in self._intervals],
        }

    def save(self, path: Path, *, stopped_early: bool = False) -> None:
        """Write a new JSON report, refusing to overwrite an existing artifact."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with atomic_text_output(path, encoding="utf-8") as stream:
            json.dump(
                self.to_dict(stopped_early=stopped_early), stream, ensure_ascii=False, indent=2
            )
            stream.write("\n")
