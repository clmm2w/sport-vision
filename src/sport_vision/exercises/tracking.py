"""Select and guard the single athlete assigned to a calibrated mat."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import hypot, isfinite

from sport_vision.exercises.situp_counter import (
    BODY_SIDES,
    MEASUREMENT_SIDES,
    Landmark,
    SitUpCounter,
)


Zone = tuple[float, float, float, float]
Pose = Sequence[Landmark]


class PoseContinuityFilter:
    """Reject isolated body jumps without inventing missing keypoints.

    The reference is a confirmed low, then the last accepted original frame.
    A long loss expires the velocity reference; the counter separately requires
    a new low, and camera identity bounds still apply before this filter.
    """

    def __init__(self) -> None:
        self._pose: Pose | None = None
        self._at: float | None = None
        self._scale = 1.0

    def reset(self, pose: Pose, now: float, scale: float) -> None:
        self._pose, self._at, self._scale = tuple(pose), now, max(6, scale)

    def accept(self, pose: Pose, now: float) -> bool:
        if len(pose) <= 24:
            return False
        if self._pose is None or self._at is None:
            return True
        if now - self._at > 0.35:
            self._pose, self._at = tuple(pose), now
            return True
        dt = max(0, now - self._at)
        previous = [self._pose[i] for i in (23, 24) if _visible(self._pose[i])]
        current = [pose[i] for i in (23, 24) if _visible(pose[i])]
        if previous and current:
            old = (
                sum(p.x for p in previous) / len(previous),
                sum(p.y for p in previous) / len(previous),
            )
            new = (
                sum(p.x for p in current) / len(current),
                sum(p.y for p in current) / len(current),
            )
            if hypot(new[0] - old[0], new[1] - old[1]) > self._scale * (0.9 + 3 * dt):
                return False
        self._pose, self._at = tuple(pose), now
        return True


# Trunk and limb connections for checking people who partially cross the test area.
BODY_EDGES = (
    (0, 11),
    (0, 12),
    (11, 12),
    (23, 24),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
    (11, 23),
    (23, 25),
    (25, 27),
    (27, 29),
    (27, 31),
    (12, 24),
    (24, 26),
    (26, 28),
    (28, 30),
    (28, 32),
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
    identity_uncertain: bool = False


@dataclass(frozen=True)
class _Torso:
    shoulder: Landmark
    hip: Landmark
    length: float


def _visible(point: Landmark, minimum: float = MIN_VISIBILITY) -> bool:
    return (
        isfinite(point.x)
        and isfinite(point.y)
        and isfinite(point.visibility)
        and point.visibility >= minimum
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


def pose_intrudes(pose: Pose, zone: Zone, *, minimum: float = MIN_VISIBILITY) -> bool:
    visible = {index: point for index, point in enumerate(pose) if _visible(point, minimum)}
    return any(_inside(point, zone) for point in visible.values()) or any(
        start in visible
        and end in visible
        and _segment_intersects(visible[start], visible[end], zone)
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
        if (
            hip_shift <= max(3.0, old.length * hip_limit)
            and 0.5 <= torso.length / old.length <= 1.8
        ):
            matches.add(side)
    return matches


def _eligible_pose(pose: Pose, sides: dict[int, _Torso]) -> Pose:
    """Keep the counter on the side(s) whose hip passed the zone check."""
    hidden = {
        index
        for side, indices in enumerate(MEASUREMENT_SIDES)
        if side not in sides
        for index in indices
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
        if (
            hypot(torso.hip.x - old.hip.x, torso.hip.y - old.hip.y) > tolerance
            or hypot(torso.shoulder.x - old.shoulder.x, torso.shoulder.y - old.shoulder.y)
            > tolerance
        ):
            return False
    return True


class TargetTracker:
    """Track a temporary geometric identity within one fixed camera view."""

    def __init__(self, hip_zone: Zone, motion_zone: Zone, *, form=None) -> None:
        self.hip_zone = hip_zone
        self.motion_zone = motion_zone
        self._form = form if form is not None else SitUpCounter()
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

        in_motion = [pose for pose in poses if pose_intrudes(pose, self.motion_zone)]
        if len(in_motion) > 1:
            return self._blocked("请让其他人离开测试区")
        if not in_motion:
            reason = "运动员已离开测试区" if self._locked else "请在垫子上躺稳"
            return self._blocked(reason)

        pose = in_motion[0]
        torsos = {
            side: torso
            for side, torso in _torsos(pose).items()
            if _inside(torso.hip, self.hip_zone)
        }
        if not torsos:
            reason = "无法确认运动员位置或身份" if self._locked else "请将髋部保持在标记区域内"
            return self._blocked(reason)

        continuous = (
            self._last_seen is not None
            and 0 <= now - self._last_seen <= MAX_SAMPLE_GAP
            and bool(
                _matching_sides(torsos, self._last_torsos, hip_limit=0.32)
                & _matching_sides(torsos, self._anchor, hip_limit=0.75)
            )
        )
        if self._locked and not continuous:
            return self._blocked("无法确认运动员身份")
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
            if (
                self._joint_loss_since is not None
                and now - self._joint_loss_since >= JOINT_LOSS_LIMIT
            ):
                return self._blocked("关节点遮挡时间过长")
            if not measurable:
                if self._joint_loss_since is None:
                    self._joint_loss_since = now
                if measurement_issue == "人体在画面中过小":
                    return TrackingResult(
                        landmarks=eligible_pose, reason="人体在画面中过小，请靠近摄像头"
                    )
                return TrackingResult(reason="跟踪中断：关节点被遮挡")
            self._joint_loss_since = None
            return TrackingResult(landmarks=eligible_pose)

        self._ready = False
        if not measurable:
            self._ready_since = None
            self._ready_anchor = {}
            if measurement_issue == "人体在画面中过小":
                return TrackingResult(reason="人体在画面中过小，请靠近摄像头")
            return TrackingResult(reason=self._form.readiness_issue(eligible_pose))
        if not self._form.can_start(eligible_pose):
            self._ready_since = None
            self._ready_anchor = {}
            return TrackingResult(
                landmarks=eligible_pose, reason=self._form.readiness_issue(eligible_pose)
            )
        # A visible shoulder/hip alone does not make that side usable by the
        # counter. Its jitter must not reset the complete side's ready hold.
        observed = self._form.observed_sides(eligible_pose)
        ready_torsos = {side: torso for side, torso in torsos.items() if side in observed}
        if self._ready_since is None or not _ready_stable(ready_torsos, self._ready_anchor):
            self._ready_since = now
            self._ready_anchor = ready_torsos
        self._ready = now - self._ready_since >= READY_SECONDS
        return TrackingResult(
            landmarks=eligible_pose,
            ready=self._ready,
            reason="" if self._ready else "请保持不动",
        )


SupportPoints = tuple[tuple[Landmark | None, Landmark | None], ...]


def support_points(pose: Pose) -> SupportPoints:
    """Take the visible hips, knees and ankles, independent of torso projection."""
    return tuple(
        (
            pose[left] if left < len(pose) and _visible(pose[left]) else None,
            pose[right] if right < len(pose) and _visible(pose[right]) else None,
        )
        for left, right in ((23, 24), (25, 26), (27, 28))
    )


def _joint_offsets(current, reference) -> tuple[tuple[float, float], ...]:
    pairs = [(p, q) for p, q in zip(current, reference) if p is not None and q is not None]
    if pairs:
        return tuple((p.x - q.x, p.y - q.y) for p, q in pairs)
    # A side-view pose may switch its only visible side during a repetition.
    first = next((point for point in current if point is not None), None)
    second = next((point for point in reference if point is not None), None)
    if first is None or second is None:
        return ()
    return ((first.x - second.x, first.y - second.y),)


def support_distance(
    current: SupportPoints,
    reference: SupportPoints,
    scale: float,
    limits: tuple[float, ...],
    *,
    align_hips: bool = False,
) -> float | None:
    """Measure lower-body displacement within the bounds of a plausible match."""
    shift_x = shift_y = 0.0
    if align_hips:
        hips = _joint_offsets(current[0], reference[0])
        if not hips:
            return None
        shift_x = sum(x for x, _ in hips) / len(hips)
        shift_y = sum(y for _, y in hips) / len(hips)
    distance = weight_sum = 0.0
    for points, previous, limit, weight in zip(current, reference, limits, (1.0, 0.6, 0.4)):
        offsets = _joint_offsets(points, previous)
        if not offsets:
            continue
        shift = sum(hypot(x - shift_x, y - shift_y) for x, y in offsets) / len(offsets)
        if shift > max(3, scale * limit):
            return None
        distance += weight * shift / scale
        weight_sum += weight
    return distance / weight_sum if weight_sum else None


def _joint_center(pose, indices):
    visible = [pose[i] for i in indices if i < len(pose) and _visible(pose[i], 0.65)]
    if not visible:
        return None
    return (sum(p.x for p in visible) / len(visible), sum(p.y for p in visible) / len(visible))


def _segment_distance(point, first, last):
    dx, dy = last[0] - first[0], last[1] - first[1]
    length = dx * dx + dy * dy
    if length < 1:
        return hypot(point[0] - first[0], point[1] - first[1])
    ratio = min(1, max(0, ((point[0] - first[0]) * dx + (point[1] - first[1]) * dy) / length))
    return hypot(point[0] - first[0] - ratio * dx, point[1] - first[1] - ratio * dy)


def pose_head_distance(pose: Pose, point) -> float | None:
    head = _joint_center(pose, (0, 7, 8))
    if head is None:
        return None
    return hypot(head[0] - point[0], head[1] - point[1])


def duplicate_pose(candidate: Pose, reference: Pose) -> bool:
    """Check whether two nearby poses describe the same visible body."""
    one, two = (
        [_joint_center(pose, (i, i + 1)) for i in (11, 23, 25, 27)]
        for pose in (candidate, reference)
    )
    if any(p is None for p in (*one[:2], *two[:2])):
        return False
    scale = min(
        hypot(one[0][0] - one[1][0], one[0][1] - one[1][1]),
        hypot(two[0][0] - two[1][0], two[0][1] - two[1][1]),
    )
    if scale <= 1:
        return False
    distances = [
        hypot(p[0] - q[0], p[1] - q[1]) / scale if p is not None and q is not None else None
        for p, q in zip(one, two)
    ]
    shoulder, hip, knee, ankle = distances
    head = _joint_center(candidate, (0, 7, 8))
    old_head = _joint_center(reference, (0, 7, 8))
    head_distance = (
        None
        if head is None or old_head is None
        else hypot(head[0] - old_head[0], head[1] - old_head[1]) / scale
    )
    if head_distance is not None and head_distance <= 0.22 and shoulder <= 0.22 and hip <= 0.3:
        return True
    if (
        shoulder <= 0.25
        and hip <= 0.28
        and knee is not None
        and knee <= 0.25
        and (ankle is None or ankle <= 0.32)
    ):
        if head_distance is None or head_distance <= 0.25:
            return True
        # 抱头坐起时，副取景可能把头部定位到手臂。只有髋、膝、踝均高度重合，
        # 才允许这一小段头部偏移，以免把靠近的两人合并。
        return (
            head_distance <= 0.35
            and hip <= 0.15
            and knee <= 0.18
            and ankle is not None
            and ankle <= 0.22
        )
    # 平躺时检测器有时把一条小腿识别成另一张脸。仅在新候选的头、肩都
    # 沿已跟踪人体的腿分布、且髋部重叠时，保留原先连续的骨架。
    if head_distance is None or head_distance < 0.6 or hip > 0.4 or None in two[2:]:
        return False
    return (
        _segment_distance(head, two[2], two[3]) <= scale * 0.28
        and min(
            _segment_distance(one[0], two[1], two[2]),
            _segment_distance(one[0], two[2], two[3]),
        )
        <= scale * 0.30
    )


def pose_repeats_leg_detection(candidate: Pose, reference: Pose, center, face) -> bool:
    """A detector can use a shin as the face, then recover the original head on recropping."""
    hip = _joint_center(reference, (23, 24))
    shoulder = _joint_center(reference, (11, 12))
    head = _joint_center(reference, (0, 7, 8))
    candidate_hip = _joint_center(candidate, (23, 24))
    candidate_head = _joint_center(candidate, (0, 7, 8))
    if None in (hip, shoulder, head, candidate_hip, candidate_head):
        return False
    scale = hypot(shoulder[0] - hip[0], shoulder[1] - hip[1])
    if (
        scale <= 1
        or hypot(center[0] - hip[0], center[1] - hip[1]) > scale * 0.72
        or hypot(candidate_hip[0] - hip[0], candidate_hip[1] - hip[1]) > scale * 0.60
        or hypot(candidate_head[0] - head[0], candidate_head[1] - head[1]) > scale * 0.40
        or hypot(face[0] - head[0], face[1] - head[1]) < scale * 0.70
    ):
        return False
    for index in (0, 1):
        knee = _joint_center(reference, (25 + index,))
        ankle = _joint_center(reference, (27 + index,))
        if (
            knee is not None
            and ankle is not None
            and _segment_distance(face, knee, ankle) <= scale * 0.24
        ):
            return True
    return False


def overlaps_tracked_body(candidate: Pose, reference: Pose) -> bool:
    """Check whether an unconfirmed crop repeats the geometry of a tracked body."""
    hip = _joint_center(reference, (23, 24))
    shoulder = _joint_center(reference, (11, 12))
    candidate_hip = _joint_center(candidate, (23, 24))
    if None in (hip, shoulder, candidate_hip):
        return False
    scale = hypot(shoulder[0] - hip[0], shoulder[1] - hip[1])
    if scale <= 1 or hypot(candidate_hip[0] - hip[0], candidate_hip[1] - hip[1]) > scale * 0.65:
        return False
    head = _joint_center(reference, (0, 7, 8))
    head_distance = None if head is None else pose_head_distance(candidate, head)
    if head_distance is not None and head_distance <= scale * 0.43:
        return True
    for indices, limit in (((25, 26), 0.35), ((27, 28), 0.28)):
        current = _joint_center(candidate, indices)
        previous = _joint_center(reference, indices)
        if (
            current is None
            or previous is None
            or hypot(current[0] - previous[0], current[1] - previous[1]) > scale * limit
        ):
            return False
    return True
