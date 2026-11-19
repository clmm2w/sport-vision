"""Count side-view sit-ups from MediaPipe pose landmarks in pixel coordinates."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import atan2, degrees, hypot, isfinite


# MediaPipe indices for shoulder, hip, elbow, knee, ankle, wrist and ear.
MEASUREMENT_SIDES = ((11, 23, 13, 25, 27, 15, 7), (12, 24, 14, 26, 28, 16, 8))
BODY_SIDES = tuple(indices[:4] for indices in MEASUREMENT_SIDES)
MIN_KNEE_ANGLE = 55.0
MAX_KNEE_ANGLE = 130.0
MAX_WRIST_EAR_RATIO = 0.45
MAX_ANKLE_SHIFT = 0.30
MAX_HIP_LIFT = 0.20
MAX_HIP_SLIDE = 0.35
OTHER_SIDE_VISIBILITY = 0.75
# Provisional lower bound for rejecting tiny image measurements. This is not a
# validated operating distance or accuracy guarantee; calibrate with real clips.
MIN_TORSO_PIXELS = 20.0


@dataclass(frozen=True)
class Landmark:
    x: float
    y: float
    visibility: float


@dataclass(frozen=True)
class CountResult:
    count: int
    phase: str
    torso_angle: float | None = None
    elbow_knee_ratio: float | None = None
    issue: str = ""


@dataclass(frozen=True)
class _Side:
    shoulder: Landmark
    hip: Landmark
    elbow: Landmark
    knee: Landmark
    ankle: Landmark
    wrist: Landmark
    ear: Landmark

    @property
    def visibility(self) -> float:
        return min(
            point.visibility
            for point in (
                self.shoulder,
                self.hip,
                self.elbow,
                self.knee,
                self.ankle,
                self.wrist,
                self.ear,
            )
        )

    @property
    def torso_length(self) -> float:
        return _distance(self.shoulder, self.hip)

    @property
    def torso_angle(self) -> float:
        return degrees(atan2(self.hip.y - self.shoulder.y, abs(self.hip.x - self.shoulder.x)))

    @property
    def elbow_knee_ratio(self) -> float:
        return _distance(self.elbow, self.knee) / self.torso_length

    def form_issue(self) -> str:
        if _distance(self.wrist, self.ear) > self.torso_length * MAX_WRIST_EAR_RATIO:
            return "请将双手保持在头部旁"
        thigh_x, thigh_y = self.hip.x - self.knee.x, self.hip.y - self.knee.y
        shin_x, shin_y = self.ankle.x - self.knee.x, self.ankle.y - self.knee.y
        cross_product = thigh_x * shin_y - thigh_y * shin_x
        dot_product = thigh_x * shin_x + thigh_y * shin_y
        knee_angle = degrees(atan2(abs(cross_product), dot_product))
        if not MIN_KNEE_ANGLE <= knee_angle <= MAX_KNEE_ANGLE or thigh_y <= 0 or shin_y <= 0:
            return "请保持屈膝"
        return ""

    def elbow_reaches_knee(self, tolerance: float) -> bool:
        if _distance(self.elbow, self.knee) <= tolerance:
            return True
        # The elbow may finish past the knee, in the direction from hip to knee.
        forward = self.knee.x - self.hip.x
        past_knee = (self.elbow.x - self.knee.x) * forward > 0
        return past_knee and abs(self.elbow.y - self.knee.y) <= tolerance


def _distance(first: Landmark, second: Landmark) -> float:
    return hypot(first.x - second.x, first.y - second.y)


class SitUpCounter:
    """Count after a confirmed down position followed by a confirmed up position."""

    def __init__(
        self,
        *,
        down_angle: float = 12.0,
        up_angle: float = 40.0,
        elbow_knee_ratio: float = 0.26,
        min_visibility: float = 0.5,
        hold_ms: int = 65,
        max_gap_ms: int = 250,
    ) -> None:
        if not 0 <= down_angle < up_angle <= 90:
            raise ValueError("角度必须满足 0 ≤ 躺下角度 < 坐起角度 ≤ 90")
        if not isfinite(elbow_knee_ratio) or elbow_knee_ratio < 0:
            raise ValueError("肘膝距离比必须为有限非负数")
        if not 0 <= min_visibility <= 1:
            raise ValueError("最低可见度必须在 0 到 1 之间")
        if hold_ms < 0 or max_gap_ms <= 0:
            raise ValueError("姿态保持时间不能为负数，最大画面间隔必须为正数")

        self.down_angle = down_angle
        self.up_angle = up_angle
        self.elbow_knee_ratio = elbow_knee_ratio
        self.min_visibility = min_visibility
        self.hold_ms = hold_ms
        self.max_gap_ms = max_gap_ms
        self.count = 0
        self._last_timestamp_ms: int | None = None
        self._selected_side: int | None = None
        self._candidate_since_ms: int | None = None
        self._candidate_sides: frozenset[int] | None = None
        self._bottom: dict[int, _Side] | None = None

    def update(self, landmarks: Sequence[Landmark] | None, timestamp_ms: int) -> CountResult:
        """Process one frame with a strictly increasing video timestamp in milliseconds."""
        issue = ""
        if self._last_timestamp_ms is not None:
            gap_ms = timestamp_ms - self._last_timestamp_ms
            if gap_ms <= 0:
                raise ValueError("视频时间戳必须严格递增")
            if gap_ms > self.max_gap_ms:
                self._reset_tracking()
                issue = "画面间隔过长"
        self._last_timestamp_ms = timestamp_ms

        sides = self._measure_sides(landmarks)
        selected = self._selected_side
        if not sides or (selected is not None and selected not in sides):
            self._reset_tracking()
            return CountResult(
                self.count, "关键点不足，跟踪丢失", issue=issue or "关键点不足，跟踪丢失"
            )
        if selected is None:
            selected = max(sides, key=lambda index: sides[index].visibility)
            self._selected_side = selected
        side = sides[selected]
        other = sides.get(1 - selected)
        # A side view can hide the far joints. Use them when the detector sees
        # the full chain clearly, and have the operator verify physical contact.
        observed = {selected: side}
        if other and other.visibility >= OTHER_SIDE_VISIBILITY:
            observed[1 - selected] = other
        if any(pose.torso_length < MIN_TORSO_PIXELS for pose in observed.values()):
            self._reset_tracking()
            return CountResult(self.count, "请靠近摄像头", issue=issue or "人体在画面中过小")
        torso_angle = side.torso_angle
        elbow_knee_ratio = side.elbow_knee_ratio

        phase = ""
        for pose in observed.values():
            phase = pose.form_issue()
            if phase:
                break
        bottom = self._bottom
        if bottom is not None and not observed.keys() <= bottom.keys():
            # A newly visible chain needs its own lying-position baseline.
            # The current frame can begin a new lying-position confirmation.
            self._bottom = bottom = None
            self._candidate_since_ms = None
            self._candidate_sides = None
            issue = issue or "观测侧发生变化"
        if bottom is not None:
            for index, pose in observed.items():
                reference = bottom[index]
                if (
                    _distance(pose.ankle, reference.ankle)
                    > reference.torso_length * MAX_ANKLE_SHIFT
                ):
                    phase = "请保持脚踝不动"
                    break
                if (
                    reference.hip.y - pose.hip.y > reference.torso_length * MAX_HIP_LIFT
                    or abs(pose.hip.x - reference.hip.x) > reference.torso_length * MAX_HIP_SLIDE
                ):
                    phase = "请将髋部保持在垫子上"
                    break

        if phase:
            self._reset_tracking()
        elif bottom is not None:
            phase = self._observe_rise(observed, bottom, timestamp_ms)
        else:
            reached_down = all(
                abs(pose.torso_angle) <= self.down_angle for pose in observed.values()
            )
            phase = "请在垫子上躺平"
            if reached_down:
                phase = "正在确认躺稳"
            if self._held(reached_down, timestamp_ms, observed):
                self._bottom = observed
                self._candidate_since_ms = None
                self._candidate_sides = None
                phase = "已就位，请坐起"

        return CountResult(self.count, phase, torso_angle, elbow_knee_ratio, issue)

    def _observe_rise(
        self, sides: dict[int, _Side], bottom: dict[int, _Side], timestamp_ms: int
    ) -> str:
        up = all(side.torso_angle >= self.up_angle for side in sides.values())
        reached_up = up and all(
            side.elbow_reaches_knee(bottom[index].torso_length * self.elbow_knee_ratio)
            for index, side in sides.items()
        )
        if self._held(reached_up, timestamp_ms, sides):
            self.count += 1
            self._bottom = None
            self._candidate_since_ms = None
            self._candidate_sides = None
            return "已计数，请重新躺下"
        if reached_up:
            return "正在确认坐起"
        return "请将双肘靠近膝部" if up else "已就位，请坐起"

    def has_measurement(self, landmarks: Sequence[Landmark]) -> bool:
        """Check keypoint availability without changing the counter."""
        return bool(self._measure_sides(landmarks)) and not self.measurement_issue(landmarks)

    def measurement_issue(self, landmarks: Sequence[Landmark]) -> str:
        """Describe a size rejection separately from missing keypoints."""
        sides = self._measure_sides(landmarks)
        if not sides:
            return ""
        selected = max(sides, key=lambda index: sides[index].visibility)
        if any(
            side.torso_length < MIN_TORSO_PIXELS
            for index, side in sides.items()
            if index == selected or side.visibility >= OTHER_SIDE_VISIBILITY
        ):
            return "人体在画面中过小"
        return ""

    def can_start(self, landmarks: Sequence[Landmark]) -> bool:
        """Check whether a frame qualifies as a starting posture."""
        return self._ready_side(self._measure_sides(landmarks)) is not None

    def observed_sides(self, landmarks: Sequence[Landmark]) -> frozenset[int]:
        """Use the same complete chains for readiness stability and scoring."""
        sides = self._measure_sides(landmarks)
        if not sides:
            return frozenset()
        selected = max(sides, key=lambda index: sides[index].visibility)
        return frozenset(
            index
            for index, side in sides.items()
            if index == selected or side.visibility >= OTHER_SIDE_VISIBILITY
        )

    def readiness_issue(self, landmarks: Sequence[Landmark]) -> str:
        """Explain a start rejection without changing landmark confidence."""
        sides = self._measure_sides(landmarks)
        if not sides:
            names = ("肩部", "髋部", "肘部", "膝部", "脚踝", "手腕", "耳部")
            missing = []
            for indices in MEASUREMENT_SIDES:
                missing.append(
                    [
                        name
                        for name, index in zip(names, indices)
                        if landmarks is None
                        or len(landmarks) <= index
                        or not all(
                            isfinite(value)
                            for value in (
                                landmarks[index].x,
                                landmarks[index].y,
                                landmarks[index].visibility,
                            )
                        )
                        or landmarks[index].visibility < self.min_visibility
                    ]
                )
            closest = min(missing, key=len)
            return "无法开始，请让以下部位清晰入镜：" + ", ".join(closest or ["完整身体关键点"])
        for index in sorted(self.observed_sides(landmarks)):
            side = sides[index]
            if side.torso_length < MIN_TORSO_PIXELS:
                return "人体在画面中过小，请靠近摄像头"
            if abs(side.torso_angle) > self.down_angle:
                return (
                    f"无法开始：躯干角度 {abs(side.torso_angle):.0f}度"
                    f"超过 {self.down_angle:.0f}度，请检查侧面取景和躺下姿势"
                )
            issue = side.form_issue()
            if issue:
                return "无法开始：" + issue
        return ""

    def arm_confirmed_down(self, landmarks: Sequence[Landmark]) -> CountResult:
        """Use the lying position already held during the station countdown."""
        sides = self._measure_sides(landmarks)
        selected = self._ready_side(sides)
        if selected is None:
            raise ValueError("尚未确认初始躺下姿势。")
        self._selected_side = selected
        side = sides[selected]
        self._bottom = {
            index: pose
            for index, pose in sides.items()
            if index == selected or pose.visibility >= OTHER_SIDE_VISIBILITY
        }
        self._candidate_since_ms = None
        self._candidate_sides = None
        return CountResult(self.count, "已就位，请坐起", side.torso_angle, side.elbow_knee_ratio)

    def _ready_side(self, sides: dict[int, _Side]) -> int | None:
        if not sides:
            return None
        selected = max(sides, key=lambda index: sides[index].visibility)
        for index, side in sides.items():
            if index == selected or side.visibility >= OTHER_SIDE_VISIBILITY:
                if (
                    side.torso_length < MIN_TORSO_PIXELS
                    or abs(side.torso_angle) > self.down_angle
                    or side.form_issue()
                ):
                    return None
        return selected

    def _held(self, matches: bool, timestamp_ms: int, sides: dict[int, _Side]) -> bool:
        if not matches:
            self._candidate_since_ms = None
            self._candidate_sides = None
            return False
        observed = frozenset(sides)
        if self._candidate_sides is not None and not observed <= self._candidate_sides:
            # A newly required side has not shared the previous hold interval.
            self._candidate_since_ms = None
        self._candidate_sides = observed
        if self._candidate_since_ms is None:
            self._candidate_since_ms = timestamp_ms
        return timestamp_ms - self._candidate_since_ms >= self.hold_ms

    def _reset_tracking(self) -> None:
        self._bottom = None
        self._selected_side = None
        self._candidate_since_ms = None
        self._candidate_sides = None

    def _measure_sides(self, landmarks: Sequence[Landmark] | None) -> dict[int, _Side]:
        sides = {}
        for index, indices in enumerate(MEASUREMENT_SIDES):
            if landmarks is None or len(landmarks) <= max(indices):
                continue
            points = [landmarks[point] for point in indices]
            if not all(
                point.visibility >= self.min_visibility
                and isfinite(point.x)
                and isfinite(point.y)
                and isfinite(point.visibility)
                for point in points
            ):
                continue
            side = _Side(*points)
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
