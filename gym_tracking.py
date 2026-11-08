"""Select and guard the single athlete assigned to a calibrated mat."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import hypot, isfinite

from situp_counter import BODY_SIDES, MEASUREMENT_SIDES, Landmark, SitUpCounter


Zone = tuple[int, int, int, int]
Pose = Sequence[Landmark]

# Trunk and limb connections for checking people who partially cross the test area.
BODY_EDGES = (
    (0, 11), (0, 12), (11, 12), (23, 24),
    (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (23, 25), (25, 27), (27, 29), (27, 31),
    (12, 24), (24, 26), (26, 28), (28, 30), (28, 32),
)
MIN_VISIBILITY = 0.5
MAX_SAMPLE_GAP = 0.25
JOINT_LOSS_LIMIT = 0.5
READY_SECONDS = 1.0
# Preparation-only jitter tolerance, independent of the wider identity limits.
# These initial image-space values require calibration against real gym clips.
READY_POSITION_RATIO = 0.10
READY_POSITION_MIN_PIXELS = 3.0


@dataclass(frozen=True)
class TrackingResult:
    landmarks: Pose | None = None
    ready: bool = False
    reason: str = ""
    retake: bool = False


@dataclass(frozen=True)
class _Torso:
    shoulder: Landmark
    hip: Landmark
    length: float


def _visible(point: Landmark) -> bool:
    return (
        isfinite(point.x) and isfinite(point.y) and isfinite(point.visibility)
        and point.visibility >= MIN_VISIBILITY
    )


def _inside(point: Landmark, zone: Zone) -> bool:
    left, top, right, bottom = zone
    return left <= point.x <= right and top <= point.y <= bottom


def _segment_intersects(start: Landmark, end: Landmark, zone: Zone) -> bool:
    """Clip a visible skeleton segment against the rectangle."""
    left, top, right, bottom = zone
    enter, leave = 0.0, 1.0
    for first, last, lower, upper in (
        (start.x, end.x, left, right),
        (start.y, end.y, top, bottom),
    ):
        step = last - first
        if step == 0:
            if not lower <= first <= upper:
                return False
            continue
        first_t, last_t = sorted(((lower - first) / step, (upper - first) / step))
        enter, leave = max(enter, first_t), min(leave, last_t)
        if enter > leave:
            return False
    return True


def _intrudes(pose: Pose, zone: Zone) -> bool:
    visible = {index: point for index, point in enumerate(pose) if _visible(point)}
    return any(_inside(point, zone) for point in visible.values()) or any(
        start in visible and end in visible and _segment_intersects(visible[start], visible[end], zone)
        for start, end in BODY_EDGES
    )


def _torsos(pose: Pose) -> dict[int, _Torso]:
    sides = {}
    for side, (shoulder_index, hip_index, _, _) in enumerate(BODY_SIDES):
        if len(pose) <= hip_index:
            continue
        shoulder, hip = pose[shoulder_index], pose[hip_index]
        if not (_visible(shoulder) and _visible(hip)):
            continue
        length = hypot(hip.x - shoulder.x, hip.y - shoulder.y)
        if length >= 1.0:
            sides[side] = _Torso(shoulder, hip, length)
    return sides


def _matching_sides(
    current: dict[int, _Torso], reference: dict[int, _Torso], *, hip_limit: float
) -> set[int]:
    matches = set()
    for side in current.keys() & reference.keys():
        torso, old = current[side], reference[side]
        hip_shift = hypot(torso.hip.x - old.hip.x, torso.hip.y - old.hip.y)
        if hip_shift <= max(3.0, old.length * hip_limit) and 0.5 <= torso.length / old.length <= 1.8:
            matches.add(side)
    return matches


def _eligible_pose(pose: Pose, sides: dict[int, _Torso]) -> Pose:
    """Keep the counter on the side(s) whose hip passed the zone check."""
    hidden = {
        index for side, indices in enumerate(MEASUREMENT_SIDES) if side not in sides for index in indices
    }
    return [
        Landmark(point.x, point.y, 0.0) if index in hidden else point
        for index, point in enumerate(pose)
    ]


def _ready_stable(current: dict[int, _Torso], reference: dict[int, _Torso]) -> bool:
    if not reference or not current.keys() <= reference.keys():
        return False
    for side, torso in current.items():
        old = reference[side]
        tolerance = max(READY_POSITION_MIN_PIXELS, old.length * READY_POSITION_RATIO)
        if (hypot(torso.hip.x - old.hip.x, torso.hip.y - old.hip.y) > tolerance
                or hypot(torso.shoulder.x - old.shoulder.x, torso.shoulder.y - old.shoulder.y) > tolerance):
            return False
    return True


class TargetTracker:
    """Track a temporary geometric identity within one fixed camera view."""

    def __init__(self, hip_zone: Zone, motion_zone: Zone) -> None:
        self.hip_zone = hip_zone
        self.motion_zone = motion_zone
        self._form = SitUpCounter()
        self.reset()

    def reset(self) -> None:
        self._locked = False
        self._ready_since: float | None = None
        self._ready_anchor: dict[int, _Torso] = {}
        self._joint_loss_since: float | None = None
        self._last_seen: float | None = None
        self._last_torsos: dict[int, _Torso] = {}
        self._anchor: dict[int, _Torso] = {}
        self._ready = False
        self._retake_reason = ""

    def lock(self) -> bool:
        if not self._ready or self._locked:
            return False
        self._locked = True
        self._ready = False
        return True

    def _blocked(self, reason: str) -> TrackingResult:
        self._ready = False
        self._ready_since = None
        self._ready_anchor = {}
        self._last_torsos = {}
        self._anchor = {}
        self._last_seen = None
        if self._locked:
            self._retake_reason = reason
        return TrackingResult(reason=reason, retake=self._locked)

    def observe(self, poses: Sequence[Pose], now: float) -> TrackingResult:
        if self._retake_reason:
            return TrackingResult(reason=self._retake_reason, retake=True)

        in_motion = [pose for pose in poses if _intrudes(pose, self.motion_zone)]
        if len(in_motion) > 1:
            return self._blocked("Keep other people clear of the test area")
        if not in_motion:
            reason = "Athlete left the test area" if self._locked else "Lie down on the mat"
            return self._blocked(reason)

        pose = in_motion[0]
        torsos = {
            side: torso for side, torso in _torsos(pose).items()
            if _inside(torso.hip, self.hip_zone)
        }
        if not torsos:
            reason = "Athlete position or identity lost" if self._locked else "Keep hips in the marked area"
            return self._blocked(reason)

        continuous = (
            self._last_seen is not None and 0 <= now - self._last_seen <= MAX_SAMPLE_GAP
            and bool(
                _matching_sides(torsos, self._last_torsos, hip_limit=0.32)
                & _matching_sides(torsos, self._anchor, hip_limit=0.75)
            )
        )
        if self._locked and not continuous:
            return self._blocked("Athlete identity cannot be confirmed")
        if not continuous:
            self._ready_since = None
            self._ready_anchor = {}
            self._anchor = torsos
        self._last_seen = now
        self._last_torsos = torsos

        eligible_pose = _eligible_pose(pose, torsos)
        measurable = self._form.has_measurement(eligible_pose)
        measurement_issue = self._form.measurement_issue(eligible_pose)
        if self._locked:
            if self._joint_loss_since is not None and now - self._joint_loss_since >= JOINT_LOSS_LIMIT:
                return self._blocked("Joint visibility lost for too long")
            if not measurable:
                if self._joint_loss_since is None:
                    self._joint_loss_since = now
                if measurement_issue:
                    return TrackingResult(landmarks=eligible_pose, reason="Subject too small - move closer to the camera")
                return TrackingResult(reason="Tracking interrupted: joints obscured")
            self._joint_loss_since = None
            return TrackingResult(landmarks=eligible_pose)

        self._ready = False
        if not measurable:
            self._ready_since = None
            self._ready_anchor = {}
            if measurement_issue:
                return TrackingResult(reason="Subject too small - move closer to the camera")
            return TrackingResult(reason="Keep your head, arms and legs visible from the side")
        if not self._form.can_start(eligible_pose):
            self._ready_since = None
            self._ready_anchor = {}
            return TrackingResult(landmarks=eligible_pose, reason="Lie flat, bend knees and keep hands at your head")
        if self._ready_since is None or not _ready_stable(torsos, self._ready_anchor):
            self._ready_since = now
            self._ready_anchor = torsos
        self._ready = now - self._ready_since >= READY_SECONDS
        return TrackingResult(
            landmarks=eligible_pose, ready=self._ready,
            reason="" if self._ready else "Hold still",
        )
