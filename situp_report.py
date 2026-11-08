"""Compact, reviewable diagnostics for a sit-up video; never store pose data."""

from dataclasses import dataclass
import json
from pathlib import Path

from local_artifacts import atomic_text_output
from situp_counter import CountResult


FORM_CUES = frozenset({
    "Keep hands by your head",
    "Keep knees bent",
    "Keep ankles still",
    "Keep hips on the mat",
})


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
            raise ValueError("Report timestamps must be non-negative integer milliseconds.")
        if self._last_ms is not None and timestamp_ms <= self._last_ms:
            raise ValueError("Report timestamps must be strictly increasing.")
        if isinstance(people, bool) or not isinstance(people, int) or people < 0:
            raise ValueError("People count must be a non-negative integer.")
        if (isinstance(result.count, bool) or not isinstance(result.count, int)
                or result.count < self.count):
            raise ValueError("Confirmed count must be a non-decreasing integer.")

        reasons = set()
        issue = getattr(result, "issue", "")
        if people > 1:
            self.multiple_people_frames += 1
            reasons.add("Multiple people detected")
        elif result.phase == "Tracking lost" or issue == "Tracking lost":
            self.tracking_lost_frames += 1
            reasons.add("Required pose landmarks unavailable")
        if result.phase in FORM_CUES:
            reasons.add(result.phase)
        # Tracking loss is normalized above, and is expected when the caller
        # intentionally submits no landmarks for an ambiguous multi-person frame.
        if issue and issue != "Tracking lost":
            reasons.add(issue)
        if issue == "Frame gap" or result.phase == "Frame gap":
            self.frame_gap_events += 1
            reasons.add("Frame gap")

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
            "status": "stopped_early" if stopped_early else ("needs_review" if self._intervals else "finished"),
            "needs_review": bool(self._intervals),
            "interpretation": (
                "Review cues from observed frames, not verified violations or a count of invalid repetitions. "
                "Interval endpoints are first and last observed video timestamps. "
                "Confirmed count does not establish scoring accuracy."
            ),
            "summary": {
                "count": self.count,
                "frames": self.frames,
                "first_timestamp_seconds": None if self._first_ms is None else self._first_ms / 1000,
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
            json.dump(self.to_dict(stopped_early=stopped_early), stream, ensure_ascii=False, indent=2)
            stream.write("\n")
