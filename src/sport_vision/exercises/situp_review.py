"""Observe sit-up motion for operator review, without certifying form or a score.

This counter is opt-in. Its counts only describe torso motion: hand position and
elbow contact are deliberately not inferred from an occluded side-view image.
The station tracker remains responsible for person identity and ready stability.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from math import atan2, degrees, hypot, isfinite

from sport_vision.exercises.situp_counter import (
    CountResult,
    Landmark,
    MAX_ANKLE_SHIFT,
    MAX_HIP_LIFT,
    MAX_HIP_SLIDE,
    MAX_KNEE_ANGLE,
    MIN_KNEE_ANGLE,
    MIN_TORSO_PIXELS,
)


CORE_SIDES = ((11, 23, 25, 27), (12, 24, 26, 28))
REVIEW_ISSUE = "复核试测：未核验手位和肘部触膝"
MIN_VISIBILITY = 0.5
DOWN_ANGLE = 30.0
UP_ANGLE = 50.0
MIN_RISE = 35.0
RETURN_TOLERANCE = 5.0
ANGLE_EPSILON = 1e-9


@dataclass(frozen=True)
class _CoreSide:
    shoulder: Landmark
    hip: Landmark
    knee: Landmark
    ankle: Landmark

    @property
    def visibility(self) -> float:
        return min(point.visibility for point in (self.shoulder, self.hip, self.knee, self.ankle))

    @property
    def torso_length(self) -> float:
        return _distance(self.shoulder, self.hip)

    @property
    def torso_angle(self) -> float:
        return degrees(atan2(self.hip.y - self.shoulder.y, abs(self.hip.x - self.shoulder.x)))

    def knee_issue(self) -> str:
        thigh_x, thigh_y = self.hip.x - self.knee.x, self.hip.y - self.knee.y
        shin_x, shin_y = self.ankle.x - self.knee.x, self.ankle.y - self.knee.y
        angle = degrees(
            atan2(abs(thigh_x * shin_y - thigh_y * shin_x), thigh_x * shin_x + thigh_y * shin_y)
        )
        if not MIN_KNEE_ANGLE <= angle <= MAX_KNEE_ANGLE or thigh_y <= 0 or shin_y <= 0:
            return "请保持屈膝"
        return ""


def _distance(first: Landmark, second: Landmark) -> float:
    return hypot(first.x - second.x, first.y - second.y)


class ReviewMotionCounter:
    """Count observed low-to-high motion; every result requires human review.

    Select one complete core side and retain it throughout a repetition. Missing
    joints, a side change, excessive baseline movement or a frame gap discard the
    pending motion. A fresh held low posture is then required, even if the first
    recovered frame shows an upright torso.
    """

    def __init__(self, *, hold_ms: int = 65, max_gap_ms: int = 250) -> None:
        if hold_ms < 0 or max_gap_ms <= 0:
            raise ValueError("姿态保持时间不能为负数，最大画面间隔必须为正数")
        self.hold_ms = hold_ms
        self.max_gap_ms = max_gap_ms
        self.count = 0
        self._last_timestamp_ms: int | None = None
        self._selected_side: int | None = None
        self._bottom: _CoreSide | None = None
        self._needs_down = True
        self._candidate_since_ms: int | None = None

    @property
    def mode(self) -> str:
        return "needs_review"

    @property
    def is_review(self) -> bool:
        return True

    def _sides(self, landmarks: Sequence[Landmark] | None) -> dict[int, _CoreSide]:
        sides = {}
        for index, indices in enumerate(CORE_SIDES):
            if landmarks is None or len(landmarks) <= max(indices):
                continue
            points = [landmarks[point] for point in indices]
            if not all(
                isfinite(point.x)
                and isfinite(point.y)
                and isfinite(point.visibility)
                and point.visibility >= MIN_VISIBILITY
                for point in points
            ):
                continue
            side = _CoreSide(*points)
            if (
                min(
                    side.torso_length,
                    _distance(side.hip, side.knee),
                    _distance(side.knee, side.ankle),
                )
                >= 1.0
            ):
                sides[index] = side
        return sides

    def _usable(self, landmarks: Sequence[Landmark] | None) -> dict[int, _CoreSide]:
        return {
            index: side
            for index, side in self._sides(landmarks).items()
            if side.torso_length >= MIN_TORSO_PIXELS
        }

    def _choose(self, sides: dict[int, _CoreSide]) -> int | None:
        if self._selected_side is not None:
            return self._selected_side if self._selected_side in sides else None
        return max(sides, key=lambda index: sides[index].visibility) if sides else None

    def observed_sides(self, landmarks: Sequence[Landmark] | None) -> frozenset[int]:
        """Return only the selected complete core chain for readiness stability."""
        selected = self._choose(self._usable(landmarks))
        return frozenset() if selected is None else frozenset((selected,))

    def has_measurement(self, landmarks: Sequence[Landmark] | None) -> bool:
        return bool(self.observed_sides(landmarks))

    def measurement_issue(self, landmarks: Sequence[Landmark] | None) -> str:
        if self.has_measurement(landmarks):
            return ""
        if self._sides(landmarks) and not self._usable(landmarks):
            return "人体在画面中过小"
        return "请在侧面画面中保持肩、髋、膝、踝清晰可见"

    def readiness_issue(self, landmarks: Sequence[Landmark] | None) -> str:
        issue = self.measurement_issue(landmarks)
        if issue:
            return issue
        sides = self._usable(landmarks)
        side = sides[self._choose(sides)]
        if side.knee_issue():
            return side.knee_issue()
        if abs(side.torso_angle) > DOWN_ANGLE + ANGLE_EPSILON:
            return "请在垫子上躺稳（躯干角度不超过30度）"
        return ""

    def can_start(self, landmarks: Sequence[Landmark] | None) -> bool:
        return not self.readiness_issue(landmarks)

    def arm_confirmed_down(self, landmarks: Sequence[Landmark]) -> CountResult:
        """Use the low posture held by the station's separate readiness check."""
        if not self.can_start(landmarks):
            raise ValueError("复核动作计数前需先保持低位姿势。")
        sides = self._usable(landmarks)
        self._selected_side = self._choose(sides)
        self._bottom = sides[self._selected_side]
        self._needs_down = False
        self._candidate_since_ms = None
        return self._result("复核试测已就位，请坐起", self._bottom)

    def update(self, landmarks: Sequence[Landmark] | None, timestamp_ms: int) -> CountResult:
        issue = ""
        if self._last_timestamp_ms is not None:
            gap = timestamp_ms - self._last_timestamp_ms
            if gap <= 0:
                raise ValueError("视频时间戳必须严格递增")
            if gap > self.max_gap_ms:
                self._reset_tracking()
                issue = "画面间隔过长"
        self._last_timestamp_ms = timestamp_ms

        sides = self._usable(landmarks)
        selected = self._choose(sides)
        if selected is None:
            reason = self.measurement_issue(landmarks)
            self._reset_tracking()
            return self._result("复核试测关键点不足，跟踪丢失", issue=issue or reason)
        self._selected_side = selected
        side = sides[selected]
        movement_issue = side.knee_issue() or self._movement_issue(side)
        if movement_issue:
            self._reset_tracking()
            return self._result(movement_issue, side, issue=issue or movement_issue)

        if self._needs_down:
            # A counted rise cannot become another rise without returning to
            # the reference low angle. A real later low refreshes that reference.
            down = self._is_down(side)
            phase = "复核试测：请回到初始低位"
            if down:
                phase = "复核试测：请保持低位姿势"
            if self._held(down, timestamp_ms):
                self._bottom = side
                self._needs_down = False
                self._candidate_since_ms = None
                phase = "复核试测已就位，请坐起"
        else:
            up = self._is_up(side)
            phase = "复核试测：请保持坐起姿势" if up else "复核试测已就位，请坐起"
            if self._held(up, timestamp_ms):
                self.count += 1
                self._needs_down = True
                self._candidate_since_ms = None
                phase = "已记录动作，请重新躺下"
        return self._result(phase, side, issue=issue)

    def _is_up(self, side):
        return (
            side.torso_angle >= UP_ANGLE - ANGLE_EPSILON
            and side.torso_angle - self._bottom.torso_angle >= MIN_RISE - ANGLE_EPSILON
        )

    def _is_down(self, side):
        return abs(side.torso_angle) <= DOWN_ANGLE + ANGLE_EPSILON and (
            self._bottom is None
            or side.torso_angle <= self._bottom.torso_angle + RETURN_TOLERANCE + ANGLE_EPSILON
        )

    def _movement_issue(self, side: _CoreSide) -> str:
        reference = self._bottom
        if reference is None:
            return ""
        if _distance(side.ankle, reference.ankle) > reference.torso_length * MAX_ANKLE_SHIFT:
            return "请保持脚踝不动"
        if (
            reference.hip.y - side.hip.y > reference.torso_length * MAX_HIP_LIFT
            or abs(side.hip.x - reference.hip.x) > reference.torso_length * MAX_HIP_SLIDE
        ):
            return "请将髋部保持在垫子上"
        return ""

    def _held(self, matches: bool, timestamp_ms: int, *, hold_ms: int | None = None) -> bool:
        if not matches:
            self._candidate_since_ms = None
            return False
        if self._candidate_since_ms is None:
            self._candidate_since_ms = timestamp_ms
        return timestamp_ms - self._candidate_since_ms >= (
            self.hold_ms if hold_ms is None else hold_ms
        )

    def _reset_tracking(self) -> None:
        self._selected_side = None
        self._bottom = None
        self._needs_down = True
        self._candidate_since_ms = None

    def _result(self, phase: str, side: _CoreSide | None = None, *, issue: str = "") -> CountResult:
        return CountResult(
            self.count,
            phase,
            None if side is None else side.torso_angle,
            issue=REVIEW_ISSUE + (f"; {issue}" if issue else ""),
        )
