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
        return min(point.visibility for point in (
            self.shoulder, self.hip, self.elbow, self.knee, self.ankle, self.wrist, self.ear
        ))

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
            return "Keep hands by your head"
        thigh_x, thigh_y = self.hip.x - self.knee.x, self.hip.y - self.knee.y
        shin_x, shin_y = self.ankle.x - self.knee.x, self.ankle.y - self.knee.y
        cross_product = thigh_x * shin_y - thigh_y * shin_x
        dot_product = thigh_x * shin_x + thigh_y * shin_y
        knee_angle = degrees(atan2(abs(cross_product), dot_product))
        if not MIN_KNEE_ANGLE <= knee_angle <= MAX_KNEE_ANGLE or thigh_y <= 0 or shin_y <= 0:
            return "Keep knees bent"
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
            raise ValueError("Angles must satisfy 0 <= down_angle < up_angle <= 90")
        if not isfinite(elbow_knee_ratio) or elbow_knee_ratio < 0:
            raise ValueError("elbow_knee_ratio must be finite and non-negative")
        if not 0 <= min_visibility <= 1:
            raise ValueError("min_visibility must be between 0 and 1")
        if hold_ms < 0 or max_gap_ms <= 0:
            raise ValueError("hold_ms must be non-negative and max_gap_ms positive")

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

    def update(
        self, landmarks: Sequence[Landmark] | None, timestamp_ms: int
    ) -> CountResult:
        """Process one frame with a strictly increasing video timestamp in milliseconds."""
        issue = ""
        if self._last_timestamp_ms is not None:
            gap_ms = timestamp_ms - self._last_timestamp_ms
            if gap_ms <= 0:
                raise ValueError("Video timestamps must be strictly increasing")
            if gap_ms > self.max_gap_ms:
                self._reset_tracking()
                issue = "Frame gap"
        self._last_timestamp_ms = timestamp_ms

        sides = self._measure_sides(landmarks)
        selected = self._selected_side
        if not sides or (selected is not None and selected not in sides):
            self._reset_tracking()
            return CountResult(self.count, "Tracking lost", issue=issue or "Tracking lost")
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
            return CountResult(self.count, "Move closer to the camera", issue=issue or "Subject too small")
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
            issue = issue or "Observation changed"
        if bottom is not None:
            for index, pose in observed.items():
                reference = bottom[index]
                if _distance(pose.ankle, reference.ankle) > reference.torso_length * MAX_ANKLE_SHIFT:
                    phase = "Keep ankles still"
                    break
                if (reference.hip.y - pose.hip.y > reference.torso_length * MAX_HIP_LIFT
                        or abs(pose.hip.x - reference.hip.x) > reference.torso_length * MAX_HIP_SLIDE):
                    phase = "Keep hips on the mat"
                    break

        if phase:
            self._reset_tracking()
        elif bottom is not None:
            phase = self._observe_rise(observed, bottom, timestamp_ms)
        else:
            reached_down = all(abs(pose.torso_angle) <= self.down_angle for pose in observed.values())
            phase = "Lie flat on the mat"
            if reached_down:
                phase = "Confirming down"
            if self._held(reached_down, timestamp_ms, observed):
                self._bottom = observed
                self._candidate_since_ms = None
                self._candidate_sides = None
                phase = "Ready - sit up"

        return CountResult(self.count, phase, torso_angle, elbow_knee_ratio, issue)

    def _observe_rise(self, sides: dict[int, _Side], bottom: dict[int, _Side], timestamp_ms: int) -> str:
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
            return "Counted - lower again"
        if reached_up:
            return "Confirming up"
        return "Bring elbows to knees" if up else "Ready - sit up"

    def has_measurement(self, landmarks: Sequence[Landmark]) -> bool:
        """Check keypoint availability without changing the counter."""
        return bool(self._measure_sides(landmarks)) and not self.measurement_issue(landmarks)

    def measurement_issue(self, landmarks: Sequence[Landmark]) -> str:
        """Describe a size rejection separately from missing keypoints."""
        sides = self._measure_sides(landmarks)
        if not sides:
            return ""
        selected = max(sides, key=lambda index: sides[index].visibility)
        if any(side.torso_length < MIN_TORSO_PIXELS
               for index, side in sides.items()
               if index == selected or side.visibility >= OTHER_SIDE_VISIBILITY):
            return "Subject too small"
        return ""

    def can_start(self, landmarks: Sequence[Landmark]) -> bool:
        """Check whether a frame qualifies as a starting posture."""
        return self._ready_side(self._measure_sides(landmarks)) is not None

    def arm_confirmed_down(self, landmarks: Sequence[Landmark]) -> CountResult:
        """Use the lying position already held during the station countdown."""
        sides = self._measure_sides(landmarks)
        selected = self._ready_side(sides)
        if selected is None:
            raise ValueError("The initial lying position has not been confirmed.")
        self._selected_side = selected
        side = sides[selected]
        self._bottom = {
            index: pose for index, pose in sides.items()
            if index == selected or pose.visibility >= OTHER_SIDE_VISIBILITY
        }
        self._candidate_since_ms = None
        self._candidate_sides = None
        return CountResult(self.count, "Ready - sit up", side.torso_angle, side.elbow_knee_ratio)

    def _ready_side(self, sides: dict[int, _Side]) -> int | None:
        if not sides:
            return None
        selected = max(sides, key=lambda index: sides[index].visibility)
        for index, side in sides.items():
            if index == selected or side.visibility >= OTHER_SIDE_VISIBILITY:
                if (side.torso_length < MIN_TORSO_PIXELS
                        or abs(side.torso_angle) > self.down_angle or side.form_issue()):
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

    def _measure_sides(
        self, landmarks: Sequence[Landmark] | None
    ) -> dict[int, _Side]:
        sides = {}
        for index, indices in enumerate(MEASUREMENT_SIDES):
            if landmarks is None or len(landmarks) <= max(indices):
                continue
            points = [landmarks[point] for point in indices]
            if not all(
                point.visibility >= self.min_visibility
                and isfinite(point.x) and isfinite(point.y) and isfinite(point.visibility)
                for point in points
            ):
                continue
            side = _Side(*points)
            if min(side.torso_length, _distance(side.hip, side.knee), _distance(side.knee, side.ankle)) >= 1.0:
                sides[index] = side
        return sides
