"""Basic full-frame sit-up counting without strict form certification."""

from dataclasses import dataclass
from math import atan2, degrees, hypot, isfinite

from sport_vision.exercises.tracking import (
    MAX_SAMPLE_GAP,
    TrackingResult,
    support_distance,
    support_points,
)
from sport_vision.exercises.situp_counter import CountResult, Landmark
from sport_vision.exercises.situp_review import ANGLE_EPSILON, DOWN_ANGLE, ReviewMotionCounter


BASIC_READY_SECONDS = 0.4
BRIEF_LOSS_MS = 350
HIGH_GAP_MS = 150
LOW_RECOVERY_SAMPLE_GAP_MS = 150
FORM_CONFIRM_MS = 100
HAND_CONFIRM_MS = 180
HEAD_HAND_RATIO = 0.65
# 宽松动作幅度与手位规则独立：手腕应在耳侧附近，不能在胸前或向前伸出。
HEAD_SIDE_HAND_RATIO = 0.35
HEAD_HAND_DROP_RATIO = 0.20
# 头顶手腕在侧拍时会略远于耳点，只扩展耳点上方的窄带。
# 不放宽横向和向下范围，也不接纳明显离头上举的双手。
HEAD_TOP_HAND_RATIO = 0.40
HEAD_TOP_HAND_RISE_RATIO = 0.30
# 用头部为参照，按躯干长度识别相邻观测中肘腕同步向下跳动。
HAND_JUMP_SAMPLE_MS = 60
HAND_JUMP_WRIST_RATIO = 0.45
HAND_JUMP_ELBOW_RATIO = 0.25
# 低位遮挡时，短时间内同时跳向头外侧下方的肘腕需要复核。
LOW_HAND_SAMPLE_MS = 140
LOW_HAND_DISPUTE_MS = 500
FOOT_LIFT_RATIO = 0.35
LOW_SHOULDER_HEIGHT = 0.25
MIN_SHOULDER_RISE = 0.55
MIN_FORWARD_TRAVEL = 0.65
# 默认采用校内完整起落规则；True 保留原先更严格的端点规则。
MOTION_STANDARDS_ENABLED = False
# 相对初始低位判定，允许合理动作差异，但不接受浅幅卷腹或顶部反弹。
BALANCED_DOWN_ANGLE = 30.0
BALANCED_UP_ANGLE = 50.0
BALANCED_MIN_RISE = 35.0
BALANCED_RETURN_TOLERANCE = 12.0
BALANCED_MIN_CYCLE_MS = 300
MOTION_NOISE_DEGREES = 10.0
# 对比已计分的回落时，按其躯干长度容忍少量肩髋投影偏差。
RETURN_HEIGHT_TOLERANCE = 0.10
RETURN_HIP_SHIFT_TOLERANCE = 0.20
MAX_HIP_LIFT_RATIO = 0.20
# 暂停用二维髋点上移判断臀部离垫；斜拍及关键点漂移会误拦正常起坐。
HIP_LIFT_CHECK_ENABLED = False
CORE_SIDES = ((11, 23, 25), (12, 24, 26))


@dataclass(frozen=True)
class _ReturnHand:
    near_head: bool
    wrist_y: float
    elbow_y: float


@dataclass
class _ReturnHandJump:
    index: int
    started_ms: int
    clear_away_since: int | None = None
    reached_low: bool = False
    near_ear: bool = False
    far_since: int | None = None


@dataclass
class _HandEvidence:
    last_near: tuple[int, float, float] | None = None
    disputed_until: int | None = None
    seen_at_top: bool = False


@dataclass(frozen=True)
class BasicSide:
    shoulder: Landmark
    hip: Landmark
    knee: Landmark

    @property
    def visibility(self):
        return min(p.visibility for p in (self.shoulder, self.hip, self.knee))

    @property
    def torso_length(self):
        return hypot(self.hip.x - self.shoulder.x, self.hip.y - self.shoulder.y)

    @property
    def torso_angle(self):
        return degrees(atan2(self.hip.y - self.shoulder.y, abs(self.hip.x - self.shoulder.x)))

    def knee_issue(self):
        # Reject standing/bending over, without imposing an exact knee angle.
        return (
            "请在垫子上完成起坐动作" if self.knee.y > self.hip.y + self.torso_length * 0.3 else ""
        )


class BasicMotionCounter(ReviewMotionCounter):
    """Count low/high motion with visible hand position and foot-lift checks.

    Motion standards can be restored without removing the original rules.
    The default requires a meaningful rise and a return near the observed low.
    A peak rebound never rearms another repetition. Hand uncertainty preserves
    the torso cycle and flags review; sustained clear violations cancel it.
    Torso loss over 350 ms, a side change or a >750 ms gap require a fresh low.
    A brief loss preserves a candidate but never emits a count by itself.
    The restored strict mode retains its original endpoints and hold times.
    """

    def __init__(
        self,
        *,
        hold_ms=65,
        max_gap_ms=750,
        up_hold_ms: int = 30,
        motion_standards: bool | None = None,
    ):
        super().__init__(hold_ms=hold_ms, max_gap_ms=max_gap_ms)
        if up_hold_ms < 0:
            raise ValueError("坐起确认时间不能为负数。")
        self.up_hold_ms = up_hold_ms
        self.motion_standards = (
            MOTION_STANDARDS_ENABLED if motion_standards is None else motion_standards
        )
        self._motion_min_angle = None
        self._motion_max_angle = None
        self._pending_motion = False
        self._motion_invalid = False
        self._cycle_started_ms = None
        self._last_low_ms = None
        self._cycle_review_issue = ""
        self._frame_form_issue = ""
        self._low_angles = []
        self._lower_reference_since = None
        self._low_recovery_since = None
        self._low_recovery_angle = None
        self._last_counted_low: BasicSide | None = None
        self._last_observed_ms = None
        self._brief_loss = False
        self._form_bad_since = None
        self._form_unknown_since = None
        self._form_blocked = ""
        self._form_recovery_since = None
        self._ankle_reference = {}
        self._low_reference = None
        self._form_bad_reason = ""
        self._last_clear_hand_ms = None
        self._return_hand_sample: tuple[int, dict[int, _ReturnHand]] | None = None
        self._return_hand_jump: _ReturnHandJump | None = None
        self._hand_confirmed_after_low = False
        self._hand_blocked_on_return = False
        self._hand_evidence = [_HandEvidence(), _HandEvidence()]
        self._last_high_ms = None
        self._high_interrupted = False
        self._posture_bad_since = None
        self._low_anchor = None
        self._reset_motion_feedback()

    def _reset_motion_feedback(self):
        self._rise_peak = None
        self._return_min = None
        self._return_peak = None
        self._motion_since = None
        self._motion_warned = False

    def _reset_tracking(self):
        super()._reset_tracking()
        self._motion_min_angle = None
        self._motion_max_angle = None
        self._pending_motion = False
        self._motion_invalid = False
        self._cycle_started_ms = None
        self._last_low_ms = None
        self._cycle_review_issue = ""
        self._low_angles = []
        self._lower_reference_since = None
        self._low_recovery_since = None
        self._low_recovery_angle = None
        self._last_counted_low = None
        self._last_clear_hand_ms = None
        self._return_hand_sample = None
        self._return_hand_jump = None
        self._hand_confirmed_after_low = False
        self._hand_blocked_on_return = False
        self._hand_evidence = [_HandEvidence(), _HandEvidence()]
        self._last_high_ms = None
        self._high_interrupted = False
        self._posture_bad_since = None
        self._reset_motion_feedback()

    def _pause_candidate(self, timestamp_ms: int) -> None:
        # Low still requires uninterrupted 65 ms evidence. A high can survive
        # a bounded unknown sample, but can only commit on a new verified frame.
        self._low_recovery_since = None
        self._high_interrupted = True
        if (
            self._needs_down
            or self._last_high_ms is None
            or timestamp_ms - self._last_high_ms > HIGH_GAP_MS
        ):
            self._candidate_since_ms = None
            self._last_high_ms = None

    @property
    def low_anchor(self) -> tuple[Landmark, ...] | None:
        return self._low_anchor

    def _motion_feedback(self, side, timestamp_ms, result, old_count):
        """Recognize a failed attempt, not an intermediate frame of a good one.

        A short rise is reported only after returning low. An incomplete return
        is reported only when a clear descent reverses into another rise.
        These observations do not change the scoring state machine.
        """
        if not self.motion_standards:
            return result
        reference = self._low_reference
        if reference is None:
            return result
        height = (side.hip.y - side.shoulder.y) / reference.torso_length
        low = (reference.hip.y - reference.shoulder.y) / reference.torso_length
        if result.count > old_count:
            self._reset_motion_feedback()
            self._return_peak = self._return_min = height
            return result
        reason = ""
        if self._needs_down:
            if self._is_down(side):
                self._reset_motion_feedback()
            elif self._return_peak is not None:
                self._return_min = min(self._return_min, height)
                if (
                    self._return_peak - self._return_min >= 0.25
                    and height - self._return_min >= 0.25
                    and not self._motion_warned
                ):
                    reason = "未躺平"
        else:
            self._return_peak = self._return_min = None
            self._rise_peak = max(height, self._rise_peak if self._rise_peak is not None else low)
            if self._is_down(side):
                if self._rise_peak - low >= 0.25:
                    reason = "未坐起"
                else:
                    self._motion_warned = False
            else:
                self._motion_since = None
        if not reason:
            self._motion_since = None
            return result
        if self._motion_since is None:
            self._motion_since = timestamp_ms
        if timestamp_ms - self._motion_since < FORM_CONFIRM_MS:
            return result
        self._motion_warned = True
        self._rise_peak = None
        self._motion_since = None
        return self._result(reason + "，本次不计", side, issue=reason)

    @property
    def mode(self):
        return "basic"

    def _held(self, matches: bool, timestamp_ms: int) -> bool:
        if not self.motion_standards:
            # 相对起落的滞回量负责防抖，不再要求躺下65ms或坐起30ms。
            self._candidate_since_ms = None
            self._high_interrupted = False
            self._last_high_ms = timestamp_ms if matches and not self._needs_down else None
            return matches
        # 仅缩短坐起确认；躺下重置和违规恢复仍沿用原来的保持时间。
        if not self._needs_down and self._high_interrupted:
            self._pause_candidate(timestamp_ms)
        self._high_interrupted = False
        held = super()._held(
            matches, timestamp_ms, hold_ms=self.hold_ms if self._needs_down else self.up_hold_ms
        )
        self._last_high_ms = timestamp_ms if matches and not self._needs_down else None
        return held

    @property
    def is_review(self):
        return False

    def _sides(self, landmarks):
        sides = {}
        for index, indices in enumerate(CORE_SIDES):
            if landmarks is None or len(landmarks) <= max(indices):
                continue
            points = [landmarks[i] for i in indices]
            if all(
                all(isfinite(v) for v in (p.x, p.y, p.visibility)) and p.visibility >= 0.5
                for p in points
            ):
                side = BasicSide(*points)
                if (
                    side.torso_length >= 1
                    and hypot(side.hip.x - side.knee.x, side.hip.y - side.knee.y) >= 1
                ):
                    sides[index] = side
        return sides

    def measurement_issue(self, landmarks):
        if self.has_measurement(landmarks):
            return ""
        if self._sides(landmarks) and not self._usable(landmarks):
            return "人体在画面中过小，请靠近摄像头"
        return "请让肩、髋、膝清晰入镜"

    def _movement_issue(self, side):
        return ""

    def _low_orientation_valid(self, side):
        """A forward fold past vertical is not a return to the lying side.

        Use the established low torso direction throughout a cycle. Before the
        first low, use a clearly projected knee direction; near-frontal knee
        projections are too ambiguous to reject an otherwise usable low.
        """
        offset = side.shoulder.x - side.hip.x
        tolerance = side.torso_length * 0.15
        if self._bottom is not None:
            reference = self._bottom.shoulder.x - self._bottom.hip.x
            return offset * reference >= -tolerance * abs(reference)
        knee_direction = side.knee.x - side.hip.x
        if abs(knee_direction) <= max(3, tolerance):
            return True
        return offset * knee_direction <= tolerance * abs(knee_direction)

    def _is_down(self, side):
        if not self.motion_standards:
            return (
                abs(side.torso_angle) <= BALANCED_DOWN_ANGLE + ANGLE_EPSILON
                and self._low_orientation_valid(side)
                and (
                    self._motion_min_angle is None
                    or side.torso_angle
                    <= self._motion_min_angle + BALANCED_RETURN_TOLERANCE + ANGLE_EPSILON
                )
            )
        height = side.hip.y - side.shoulder.y
        return (
            abs(side.torso_angle) <= DOWN_ANGLE + ANGLE_EPSILON
            and abs(height) <= side.torso_length * LOW_SHOULDER_HEIGHT
        )

    def _matches_counted_low(self, side: BasicSide) -> bool:
        reference = self._last_counted_low
        if reference is None or min(reference.visibility, side.visibility) < 0.8:
            return False
        scale = reference.torso_length
        hip_dx = side.hip.x - reference.hip.x
        hip_dy = side.hip.y - reference.hip.y
        shoulder_dy = side.shoulder.y - reference.shoulder.y
        return (
            hypot(hip_dx, hip_dy) <= scale * RETURN_HIP_SHIFT_TOLERANCE
            and abs(shoulder_dy) <= scale * RETURN_HEIGHT_TOLERANCE
            and abs(hip_dy - shoulder_dy) <= scale * RETURN_HEIGHT_TOLERANCE
        )

    def readiness_issue(self, landmarks):
        if not self.motion_standards:
            issue = self.measurement_issue(landmarks)
            if issue:
                return issue
            sides = self._usable(landmarks)
            side = sides[self._choose(sides)]
            issue = side.knee_issue()
            if issue:
                return issue
            if abs(side.torso_angle) > BALANCED_DOWN_ANGLE + ANGLE_EPSILON:
                return "请将肩背放低，建立起坐参考位置"
            if not self._low_orientation_valid(side):
                return "请将肩背向后回落，建立起坐参考位置"
            reason, unknown = self._form_status(landmarks)
            return "" if unknown else reason
        issue = super().readiness_issue(landmarks)
        if issue:
            return issue
        sides = self._usable(landmarks)
        if not self._is_down(sides[self._choose(sides)]):
            return "请将肩背放低，回到初始躺平位置"
        return ""

    def _is_up(self, side):
        if not self.motion_standards:
            return (
                side.torso_angle >= BALANCED_UP_ANGLE - ANGLE_EPSILON
                and side.torso_angle - self._motion_min_angle >= BALANCED_MIN_RISE - ANGLE_EPSILON
            )
        reference = self._bottom
        length = reference.torso_length
        direction = 1 if reference.knee.x > reference.hip.x else -1
        rise = (side.hip.y - side.shoulder.y) - (reference.hip.y - reference.shoulder.y)
        travel = (
            (side.shoulder.x - side.hip.x) - (reference.shoulder.x - reference.hip.x)
        ) * direction
        return (
            super()._is_up(side)
            and rise >= length * MIN_SHOULDER_RISE
            and travel >= length * MIN_FORWARD_TRAVEL
            and side.shoulder.y <= side.knee.y - length * 0.10
        )

    def _hip_issue(self, side):
        if not HIP_LIFT_CHECK_ENABLED:
            return ""
        reference = self._bottom or self._low_reference
        if reference is None:
            return ""
        if reference.hip.y - side.hip.y > reference.torso_length * MAX_HIP_LIFT_RATIO:
            return "臀部明显离垫"
        return ""

    @staticmethod
    def _visible(point, threshold=0.5):
        return (
            all(isfinite(v) for v in (point.x, point.y, point.visibility))
            and point.visibility >= threshold
        )

    def _remember_feet(self, landmarks):
        for side, torso in self._usable(landmarks).items():
            if len(landmarks) > 27 + side and self._visible(landmarks[27 + side], 0.7):
                self._ankle_reference[side] = (
                    landmarks[27 + side].y - torso.hip.y,
                    torso.torso_length,
                )

    def arm_confirmed_down(self, landmarks):
        result = super().arm_confirmed_down(landmarks)
        for evidence in self._hand_evidence:
            evidence.seen_at_top = False
        self._motion_min_angle = self._bottom.torso_angle
        self._motion_max_angle = self._bottom.torso_angle
        self._pending_motion = False
        self._motion_invalid = False
        self._cycle_started_ms = None
        self._last_low_ms = self._last_timestamp_ms
        self._cycle_review_issue = self._frame_form_issue
        self._low_angles = [self._bottom.torso_angle]
        self._lower_reference_since = None
        self._low_recovery_since = None
        self._low_recovery_angle = None
        self._low_reference = self._bottom
        self._remember_feet(landmarks)
        self._low_anchor = tuple(landmarks)
        return result

    def _head_points(self, landmarks):
        head = [
            landmarks[i]
            for i in ((0, 7, 8) if self.motion_standards else (7, 8))
            if len(landmarks) > i and self._visible(landmarks[i], 0.6)
        ]
        if not head and not self.motion_standards and self._visible(landmarks[0], 0.6):
            return [landmarks[0]]
        return head

    def _hand_scale(self, torso):
        return max(
            torso.torso_length,
            self._low_reference.torso_length if self._low_reference is not None else 0,
        )

    def _form_status(self, landmarks, *, disputed_wrist=None):
        """Check visible hand/head proximity and clear foot lifting.

        Keep the last low torso scale: the projected torso can shorten sharply
        at the top. An uncertain far wrist is not evidence of a violation;
        at least one visible hand is still required to certify a repetition.
        """
        sides = self._usable(landmarks)
        selected = self._choose(sides)
        if selected is None:
            return "手位不清楚，暂停确认动作", True
        hip_issue = self._hip_issue(sides[selected])
        if hip_issue:
            return hip_issue, False
        head = self._head_points(landmarks)
        hand_issue = ("", False)
        if not self.motion_standards:
            hand_issue = self._head_side_hands(
                landmarks, sides[selected], selected, head, disputed_wrist=disputed_wrist
            )
            if hand_issue[0] and not hand_issue[1]:
                return hand_issue
        checked = 0
        for index, torso in sides.items():
            threshold = 0.5 if index == selected else 0.8
            wrist = landmarks[15 + index]
            if (
                self.motion_standards
                and head
                and self._visible(wrist, threshold)
                and torso.visibility >= threshold
            ):
                distance = min(hypot(wrist.x - p.x, wrist.y - p.y) for p in head)
                scale = self._hand_scale(torso)
                if distance <= scale * HEAD_HAND_RATIO:
                    checked += 1
                elif (
                    self._visible(wrist, 0.8)
                    and torso.visibility >= 0.7
                    and any(self._visible(point, 0.8) for point in head)
                ):
                    return "手部离开头侧", False
            ankle = landmarks[27 + index] if len(landmarks) > 27 + index else None
            if ankle is not None and self._visible(ankle, 0.7) and torso.visibility >= threshold:
                relative_height = ankle.y - torso.hip.y
                reference = self._ankle_reference.get(index)
                if relative_height < -torso.torso_length * FOOT_LIFT_RATIO or (
                    reference is not None
                    and reference[0] - relative_height > reference[1] * FOOT_LIFT_RATIO
                ):
                    return "脚部明显抬起", False
        if not self.motion_standards:
            return hand_issue
        return ("", False) if checked else ("手位不清楚，暂停确认动作", True)

    @staticmethod
    def _hand_near_head(wrist, point, scale):
        dx, dy = abs(wrist.x - point.x), wrist.y - point.y
        distance = hypot(dx, dy)
        return (
            distance <= scale * HEAD_SIDE_HAND_RATIO and dy <= scale * HEAD_HAND_DROP_RATIO
        ) or (
            distance <= scale * HEAD_TOP_HAND_RATIO
            and dx <= scale * HEAD_SIDE_HAND_RATIO
            and -scale * HEAD_TOP_HAND_RISE_RATIO <= dy <= 0
        )

    def _head_side_hands(self, landmarks, torso, selected, head, *, disputed_wrist=None):
        """Check clear wrists independently of the far-side shoulder/hip/knee chain."""
        scale = self._hand_scale(torso)
        checked = False
        uncertain = False
        disputed = False
        for index in (0, 1):
            if index == disputed_wrist:
                continue
            wrist = landmarks[15 + index]
            threshold = 0.5 if index == selected else 0.8
            if not head or not self._visible(wrist, threshold):
                continue
            near_head = any(self._hand_near_head(wrist, point, scale) for point in head)
            if near_head:
                checked = True
            elif (
                self._visible(wrist, 0.8)
                and torso.visibility >= 0.7
                and any(self._visible(point, 0.8) for point in head)
            ):
                evidence = self._hand_evidence[index]
                if (
                    disputed_wrist is not None
                    or disputed
                    or evidence.disputed_until is None
                    or not self._projects_below_head(landmarks, torso, scale, index)
                    or (self._pending_motion and self._is_down(torso) and not evidence.seen_at_top)
                ):
                    return "手部离开头侧", False
                disputed = uncertain = True
            else:
                # 看见另一只手在区域外但证据不足时，不能被合格手覆盖。
                uncertain = True
        return ("", False) if checked and not uncertain else ("手位不清楚，暂停确认动作", True)

    def _projects_below_head(self, landmarks, torso, scale, index):
        nose = landmarks[0]
        wrist, elbow = landmarks[15 + index], landmarks[13 + index]
        direction = 1 if torso.shoulder.x > torso.hip.x else -1
        return (
            abs(torso.torso_angle) <= BALANCED_DOWN_ANGLE
            and self._low_orientation_valid(torso)
            and self._visible(nose, 0.8)
            and self._visible(wrist, 0.8)
            and self._visible(elbow, 0.8)
            and direction * (wrist.x - nose.x) >= 0.25 * scale
            and direction * (elbow.x - nose.x) >= 0.10 * scale
            and wrist.y - nose.y >= 0.36 * scale
            and elbow.y - nose.y >= 0.30 * scale
        )

    def _observe_hand_evidence(self, landmarks, timestamp_ms):
        sides = self._usable(landmarks)
        selected = self._choose(sides)
        torso = sides[selected]
        scale = self._hand_scale(torso)
        head = self._head_points(landmarks)
        nose = landmarks[0]
        for index, evidence in enumerate(self._hand_evidence):
            wrist, elbow = landmarks[15 + index], landmarks[13 + index]
            wrist_y, elbow_y = wrist.y - nose.y, elbow.y - nose.y
            near = any(self._hand_near_head(wrist, point, scale) for point in head)
            if evidence.disputed_until is not None and timestamp_ms >= evidence.disputed_until:
                evidence.disputed_until = None
                if self._pending_motion:
                    self._motion_invalid = True
            if (
                near
                and self._visible(nose, 0.8)
                and self._visible(wrist, 0.5 if index == selected else 0.8)
                and self._visible(elbow, 0.7)
            ):
                evidence.last_near = timestamp_ms, wrist_y, elbow_y
                evidence.disputed_until = None
                if (
                    self._motion_min_angle is not None
                    and self._is_up(torso)
                    and self._visible(wrist, 0.7)
                ):
                    evidence.seen_at_top = True
            elif (
                evidence.disputed_until is None
                and not near
                and evidence.last_near is not None
                and self._projects_below_head(landmarks, torso, scale, index)
            ):
                previous_ms, previous_wrist, previous_elbow = evidence.last_near
                if (
                    timestamp_ms - previous_ms <= LOW_HAND_SAMPLE_MS
                    and wrist_y - previous_wrist >= 0.30 * scale
                    and elbow_y - previous_elbow >= 0.17 * scale
                ):
                    evidence.disputed_until = timestamp_ms + LOW_HAND_DISPUTE_MS

    def _track_return_hands(self, landmarks, timestamp_ms, *, hand_away) -> _ReturnHandJump | None:
        """回落时肘腕定位存疑，先等待同一只手重新可确认。"""
        if not self._pending_motion:
            self._return_hand_sample = self._return_hand_jump = None
            return None
        sides = self._usable(landmarks)
        selected = self._choose(sides)
        torso = sides[selected]
        scale = self._hand_scale(torso)
        head = self._head_points(landmarks)
        nose = landmarks[0]
        wrists = landmarks[15:17]
        near = [
            self._visible(wrist, 0.5 if index == selected else 0.8)
            and any(self._hand_near_head(wrist, point, scale) for point in head)
            for index, wrist in enumerate(wrists)
        ]
        jump = self._return_hand_jump
        if jump is not None:
            if timestamp_ms - jump.started_ms >= BRIEF_LOSS_MS:
                self._return_hand_jump = self._return_hand_sample = None
                return jump
            if not near[jump.index]:
                return jump
            self._hand_confirmed_after_low = jump.reached_low
            self._return_hand_jump = self._return_hand_sample = None

        previous = self._return_hand_sample
        arms = {
            i: _ReturnHand(near[i], wrist.y - nose.y, elbow.y - nose.y)
            for i, (wrist, elbow) in enumerate(zip(wrists, landmarks[13:15]))
            if self._visible(nose, 0.8) and self._visible(wrist) and self._visible(elbow, 0.7)
        }
        self._return_hand_sample = timestamp_ms, arms
        if (
            not hand_away
            or abs(torso.torso_angle) > BALANCED_DOWN_ANGLE
            or not self._low_orientation_valid(torso)
        ):
            return None
        last_near = self._hand_evidence[selected].last_near
        if (
            last_near is not None
            and timestamp_ms - last_near[0] <= LOW_HAND_SAMPLE_MS
            and not near[selected]
            and self._low_wrist_may_be_occluded(landmarks, selected, scale)
        ):
            self._return_hand_jump = _ReturnHandJump(selected, timestamp_ms, near_ear=True)
            return self._return_hand_jump
        if previous is None or timestamp_ms - previous[0] > HAND_JUMP_SAMPLE_MS:
            return None
        for index, arm in arms.items():
            old_arm = previous[1].get(index)
            if (
                old_arm is not None
                and old_arm.near_head
                and not arm.near_head
                and self._visible(wrists[index], 0.8)
                and near[1 - index]
                and self._visible(wrists[1 - index], 0.8)
                and arm.wrist_y - old_arm.wrist_y >= scale * HAND_JUMP_WRIST_RATIO
                and arm.elbow_y - old_arm.elbow_y >= scale * HAND_JUMP_ELBOW_RATIO
            ):
                self._return_hand_jump = _ReturnHandJump(index, timestamp_ms)
                return self._return_hand_jump
        return None

    def _low_wrist_may_be_occluded(self, landmarks, index, scale):
        wrist, elbow = landmarks[15 + index], landmarks[13 + index]
        return (
            self._visible(wrist, 0.8)
            and self._visible(elbow, 0.8)
            and any(
                self._visible(ear, 0.8)
                and abs(wrist.x - ear.x) <= 0.30 * scale
                and HEAD_HAND_DROP_RATIO * scale < wrist.y - ear.y
                and (distance := hypot(wrist.x - ear.x, wrist.y - ear.y)) <= 0.45 * scale
                and distance + 0.03 * scale <= hypot(elbow.x - ear.x, elbow.y - ear.y)
                for ear in landmarks[7:9]
            )
        )

    def _hand_clearly_far(self, landmarks, index):
        wrist = landmarks[15 + index]
        head = [point for point in self._head_points(landmarks) if self._visible(point, 0.8)]
        sides = self._usable(landmarks)
        scale = self._hand_scale(sides[self._choose(sides)])
        return (
            self._visible(wrist, 0.8)
            and bool(head)
            and all(hypot(wrist.x - point.x, wrist.y - point.y) > 0.50 * scale for point in head)
        )

    def _guard_balanced_form(self, landmarks, timestamp_ms):
        self._observe_hand_evidence(landmarks, timestamp_ms)
        reason, unknown = self._form_status(landmarks)
        jump = self._track_return_hands(landmarks, timestamp_ms, hand_away=reason == "手部离开头侧")
        if jump is not None:
            expired = timestamp_ms - jump.started_ms >= BRIEF_LOSS_MS
            if expired:
                self._pending_motion = False
                self._motion_invalid = True
            other_reason, other_unknown = self._form_status(landmarks, disputed_wrist=jump.index)
            if other_reason and not other_unknown:
                # 单独确认另一只手和脚部，跳点不能掩盖清楚的违规。
                reason, unknown = other_reason, False
                jump.clear_away_since = None
                jump.far_since = None
            else:
                if reason != "手部离开头侧":
                    jump.clear_away_since = None
                elif jump.clear_away_since is None:
                    jump.clear_away_since = timestamp_ms
                if jump.near_ear:
                    if reason == "手部离开头侧" and self._hand_clearly_far(landmarks, jump.index):
                        if jump.far_since is None:
                            jump.far_since = timestamp_ms
                        elif timestamp_ms - jump.far_since >= HAND_CONFIRM_MS:
                            # 从近耳遮挡变成清晰的离头动作时，继续按原时长拒计。
                            self._pending_motion = False
                            self._motion_invalid = True
                            self._return_hand_jump = None
                            expired = True
                    else:
                        jump.far_since = None
                if not expired:
                    jump.reached_low = jump.reached_low or self._at_return_low(landmarks)
                    self._form_bad_since = None
                    self._form_bad_reason = ""
                    self._cycle_review_issue = "手位不清楚，请复核"
                    return self._result(
                        "动作待确认，请保持抱头并回落", issue=self._cycle_review_issue
                    )
                if jump.clear_away_since is not None:
                    self._form_bad_since = jump.clear_away_since
                    self._form_bad_reason = reason
        if unknown:
            self._form_bad_since = None
            self._form_bad_reason = ""
            self._frame_form_issue = "手位不清楚，请复核"
            self._cycle_review_issue = self._frame_form_issue
            if self._form_blocked:
                self._form_recovery_since = None
                return self._result(
                    "本次动作未计入，请恢复姿势并重新躺稳", issue=self._form_blocked
                )
            return None
        if reason:
            self._form_recovery_since = None
            if self._form_bad_since is None or self._form_bad_reason != reason:
                self._form_bad_since = timestamp_ms
            self._form_bad_reason = reason
            confirm_ms = HAND_CONFIRM_MS if reason == "手部离开头侧" else FORM_CONFIRM_MS
            if timestamp_ms - self._form_bad_since >= confirm_ms:
                blocked_on_return = self._hand_blocked_on_return
                if reason == "手部离开头侧" and self._needs_down:
                    blocked_on_return = (
                        blocked_on_return
                        or self._at_return_low(landmarks)
                        or (jump is not None and jump.reached_low)
                    )
                self._form_blocked = reason
                self._reset_tracking()
                self._hand_blocked_on_return = reason == "手部离开头侧" and blocked_on_return
                return self._result(reason + "，本次不计；请恢复姿势并重新躺稳", issue=reason)
            self._frame_form_issue = reason + "，请复核"
            self._cycle_review_issue = self._frame_form_issue
            return None
        self._form_bad_since = None
        self._form_bad_reason = ""
        self._last_clear_hand_ms = timestamp_ms
        if self._form_blocked:
            if not self.can_start(landmarks):
                self._form_recovery_since = None
            elif self._hand_blocked_on_return or (
                self._form_recovery_since is not None
                and timestamp_ms - self._form_recovery_since >= self.hold_ms
            ):
                # 上一次已确认回落，当前清晰低位即可为下一次起坐重新就位。
                self._form_blocked = ""
                self._hand_blocked_on_return = False
                self._form_recovery_since = None
                return self.arm_confirmed_down(landmarks)
            elif self._form_recovery_since is None:
                self._form_recovery_since = timestamp_ms
            return self._result("本次动作未计入，请恢复姿势并重新躺稳", issue=self._form_blocked)
        return None

    def _at_return_low(self, landmarks):
        sides = self._usable(landmarks)
        return self._is_down(sides[self._choose(sides)])

    def _guard_form(self, landmarks, timestamp_ms):
        if not self.motion_standards:
            return self._guard_balanced_form(landmarks, timestamp_ms)
        reason, unknown = self._form_status(landmarks)
        if reason:
            if not self.motion_standards and not unknown:
                # 任何明确违规都取消待确认动作；180ms只用于持续违规提示。
                if self._needs_down and self._bottom is not None:
                    self._pending_motion = False
                    self._motion_invalid = True
                else:
                    # 尚未起身时丢弃参考，恢复后的清楚姿态重新建立基线。
                    # 回落途中的一帧异常不能污染之后尚未开始的动作。
                    self._reset_tracking()
            # Visible torso motion may confirm a low while recently verified
            # hands are briefly occluded. Never certify a high this way, nor
            # use an unknown hand to clear a confirmed form violation.
            sides = self._usable(landmarks)
            selected = self._choose(sides)
            if unknown:
                if self._form_unknown_since is None:
                    self._form_unknown_since = timestamp_ms
                if (
                    self.motion_standards
                    and not self._form_blocked
                    and self._form_bad_since is None
                    and self._last_clear_hand_ms is not None
                    and timestamp_ms - self._last_clear_hand_ms <= BRIEF_LOSS_MS
                    and selected is not None
                    and self._is_down(sides[selected])
                ):
                    return None
            if unknown:
                self._pause_candidate(timestamp_ms)
            else:
                self._candidate_since_ms = None
                self._last_high_ms = None
            self._form_recovery_since = None
            if unknown:
                self._form_bad_since = None
                if self._form_unknown_since is None:
                    self._form_unknown_since = timestamp_ms
                if timestamp_ms - self._form_unknown_since > BRIEF_LOSS_MS:
                    self._reset_tracking()
            else:
                self._form_unknown_since = None
                if self._form_bad_since is None or self._form_bad_reason != reason:
                    self._form_bad_since = timestamp_ms
                self._form_bad_reason = reason
                confirm_ms = HAND_CONFIRM_MS if reason == "手部离开头侧" else FORM_CONFIRM_MS
                if timestamp_ms - self._form_bad_since >= confirm_ms:
                    self._form_blocked = reason
                    self._reset_tracking()
            message = (
                self._form_blocked + "，本次不计；请恢复姿势并重新躺稳"
                if self._form_blocked
                else reason + "，请保持双手在头侧、肩背和臀部回落、脚部落地"
            )
            return self._result(message, issue=reason)
        self._form_bad_since = None
        if (
            self._form_unknown_since is not None
            and timestamp_ms - self._form_unknown_since > BRIEF_LOSS_MS
        ):
            self._reset_tracking()
        self._form_unknown_since = None
        self._last_clear_hand_ms = timestamp_ms
        if self._form_blocked:
            if not self.can_start(landmarks):
                self._form_recovery_since = None
            elif self._form_recovery_since is None:
                self._form_recovery_since = timestamp_ms
            elif timestamp_ms - self._form_recovery_since >= self.hold_ms:
                self._form_blocked = ""
                self._form_recovery_since = None
                # Recovery already held a valid low. Reuse it immediately
                # instead of imposing a second endpoint confirmation.
                return self.arm_confirmed_down(landmarks)
            return self._result("本次动作未计入，请恢复姿势并重新躺稳", issue=self._form_blocked)
        return None

    def _update_relative_motion(self, landmarks, timestamp_ms):
        """Count one complete low/high/low cycle, retaining a fixed low reference."""
        self._last_timestamp_ms = timestamp_ms
        sides = self._usable(landmarks)
        selected = self._choose(sides)
        if selected is None:
            self._reset_tracking()
            return self._result(
                "起坐动作关键点不足，跟踪丢失", issue=self.measurement_issue(landmarks)
            )
        self._selected_side = selected
        side = sides[selected]
        if side.torso_angle < -BALANCED_DOWN_ANGLE - ANGLE_EPSILON:
            self._reset_tracking()
            return self._result("关键点姿态异常，请重新回落", side, issue="躯干角度异常，请复核")
        if self._bottom is None:
            if not self.can_start(landmarks):
                return self._result(self.readiness_issue(landmarks), side)
            return self.arm_confirmed_down(landmarks)
        angle = side.torso_angle
        if abs(angle) <= BALANCED_DOWN_ANGLE + ANGLE_EPSILON and self._low_orientation_valid(side):
            self._low_angles = (self._low_angles + [angle])[-3:]
            if len(self._low_angles) == 3:
                # 接近返回容差下限的负角度还不能触发异常恢复，需持续稳定再
                # 下调参考，避免几帧偏差永久压低门槛。更低的异常值仍走
                # 既有恢复流程；正常低位与只降不升的约束保持不变。
                candidate = sorted(self._low_angles)[1]
                if candidate >= -MOTION_NOISE_DEGREES or candidate < -BALANCED_RETURN_TOLERANCE:
                    self._motion_min_angle = min(self._motion_min_angle, candidate)
                    self._lower_reference_since = None
                elif candidate < self._motion_min_angle:
                    if self._lower_reference_since is None:
                        self._lower_reference_since = timestamp_ms
                    elif timestamp_ms - self._lower_reference_since >= 200:
                        self._motion_min_angle = min(self._motion_min_angle, candidate)
                else:
                    self._lower_reference_since = None
        else:
            self._lower_reference_since = None
        if not self._needs_down:
            if (
                angle <= self._motion_min_angle + MOTION_NOISE_DEGREES
                and self._low_orientation_valid(side)
            ):
                self._last_low_ms = timestamp_ms
                self._cycle_started_ms = None
            elif self._cycle_started_ms is None:
                self._cycle_started_ms = (
                    timestamp_ms if self._last_low_ms is None else self._last_low_ms
                )
            if self._is_up(side):
                self._needs_down = True
                self._motion_max_angle = angle
                self._pending_motion = not self._motion_invalid
            else:
                return self._result("基本计数已就位，请开始动作", side)
        self._motion_max_angle = max(self._motion_max_angle, angle)
        # 等同一只手恢复清晰期间，低位已被独立观测到。仍在低位范围时可确认
        # 该次起落，避免手位刚恢复便把这次与下一次合并。
        hand_confirmed_low = (
            self._hand_confirmed_after_low
            and abs(angle) <= BALANCED_DOWN_ANGLE
            and self._low_orientation_valid(side)
        )
        ordinary_low = self._is_down(side)
        recovered_low = False
        if not (ordinary_low or hand_confirmed_low):
            reference_outlier = self._motion_min_angle < -BALANCED_RETURN_TOLERANCE
            # 已确认的深低位仍按原参考判定回落。
            near_level_return = (
                self._motion_min_angle >= -MOTION_NOISE_DEGREES
                and abs(angle) <= BALANCED_RETURN_TOLERANCE
            )
            if (
                (reference_outlier or near_level_return)
                and abs(angle) <= BALANCED_DOWN_ANGLE
                and self.can_start(landmarks)
            ):
                if self._low_recovery_since is None or abs(angle - self._low_recovery_angle) > 5:
                    self._low_recovery_since = timestamp_ms
                    self._low_recovery_angle = angle
                elif timestamp_ms - self._low_recovery_since >= 200:
                    recovered_low = near_level_return and self._matches_counted_low(side)
                    if not recovered_low:
                        self.arm_confirmed_down(landmarks)
                        return self._result(
                            "低位参考已重新建立，请继续", side, issue="低位参考变化，请复核"
                        )
            else:
                self._low_recovery_since = None
            if not recovered_low:
                phase = (
                    "动作待确认，请保持抱头并回落"
                    if self._pending_motion
                    else "本次动作已取消，请回落后继续"
                )
                return self._result(phase, side)
        if any(evidence.disputed_until is not None for evidence in self._hand_evidence):
            self._cycle_review_issue = "手位不清楚，请复核"
            return self._result("已回落，请保持双手在头侧", side, issue=self._cycle_review_issue)
        if not self.can_start(landmarks):
            return self._result("已回落，请保持双手在头侧", side)
        confirmed = (
            self._pending_motion
            and not self._motion_invalid
            and self._cycle_started_ms is not None
            and timestamp_ms - self._cycle_started_ms >= BALANCED_MIN_CYCLE_MS
        )
        review_issue = self._cycle_review_issue
        low_angle = angle if recovered_low else self._motion_min_angle
        if confirmed:
            self.count += 1
            # 仅用按原角度门槛计分的近水平回落作为对照，避免补偿逐次抬高。
            if ordinary_low and abs(angle) <= BALANCED_RETURN_TOLERANCE:
                self._last_counted_low = side
        self.arm_confirmed_down(landmarks)
        self._motion_min_angle = low_angle
        return self._result(
            "已记录动作，请继续" if confirmed else "基本计数已就位，请开始动作",
            side,
            issue=review_issue if confirmed else "",
        )

    def update(self, landmarks, timestamp_ms):
        self._frame_form_issue = ""
        self._hand_confirmed_after_low = False
        if self._last_timestamp_ms is not None:
            gap = timestamp_ms - self._last_timestamp_ms
            if gap <= 0:
                raise ValueError("视频时间戳必须严格递增")
            if gap > LOW_RECOVERY_SAMPLE_GAP_MS:
                self._low_recovery_since = None
            if gap > self.max_gap_ms:
                self._form_bad_since = None
                self._form_recovery_since = None
                self._reset_tracking()
        lost_for = None if self._last_observed_ms is None else timestamp_ms - self._last_observed_ms
        usable = self._usable(landmarks)
        if not usable:
            self._lower_reference_since = None
            self._reset_motion_feedback()
            self._form_bad_since = None
            self._form_recovery_since = None
            self._posture_bad_since = None
            if self._return_hand_jump is not None:
                self._return_hand_jump.clear_away_since = None
                self._return_hand_jump.far_since = None
        if (
            not usable
            and self._bottom is not None
            and lost_for is not None
            and lost_for <= min(BRIEF_LOSS_MS, self.max_gap_ms)
        ):
            self._brief_loss = True
            self._pause_candidate(timestamp_ms)
            self._last_timestamp_ms = timestamp_ms
            return self._result("关键点短暂丢失，暂停计数", issue="关键点短暂丢失")
        if self._brief_loss and lost_for > min(BRIEF_LOSS_MS, self.max_gap_ms):
            self._reset_tracking()
        self._brief_loss = False
        if not self._needs_down and self._high_interrupted:
            self._pause_candidate(timestamp_ms)
        if usable:
            if (
                not self.motion_standards
                and self._selected_side is not None
                and self._selected_side not in usable
            ):
                # 观测侧切换不是短暂遮挡，不能把两侧姿态拼成一个待确认动作。
                self._reset_tracking()
            selected = self._choose(usable)
            if selected is not None and usable[selected].knee_issue():
                if self._posture_bad_since is None:
                    self._posture_bad_since = timestamp_ms
                self._pause_candidate(timestamp_ms)
                if timestamp_ms - self._posture_bad_since >= FORM_CONFIRM_MS:
                    bad_since = self._posture_bad_since
                    self._reset_tracking()
                    self._posture_bad_since = bad_since
                    self._last_timestamp_ms = timestamp_ms
                    return self._result("请在垫子上完成起坐动作", issue="请在垫子上完成起坐动作")
                self._last_timestamp_ms = timestamp_ms
                return self._result("关键点姿态异常，暂停确认动作", issue="请在垫子上完成起坐动作")
            self._posture_bad_since = None
            guarded = self._guard_form(landmarks, timestamp_ms)
            if guarded is not None:
                self._reset_motion_feedback()
                self._low_recovery_since = None
                self._last_timestamp_ms = timestamp_ms
                self._last_observed_ms = timestamp_ms
                return guarded
        old_bottom = self._bottom
        old_count = self.count
        result = (
            super().update(landmarks, timestamp_ms)
            if self.motion_standards
            else self._update_relative_motion(landmarks, timestamp_ms)
        )
        if self._bottom is not None and self._bottom is not old_bottom and not self._needs_down:
            if self.motion_standards:
                self._motion_min_angle = self._bottom.torso_angle
                self._motion_max_angle = self._bottom.torso_angle
            self._low_reference = self._bottom
            self._remember_feet(landmarks)
            self._low_anchor = tuple(landmarks)
        if result.count > old_count:
            self._motion_max_angle = usable[self._selected_side].torso_angle
        if usable:
            self._last_observed_ms = timestamp_ms
            if self._selected_side in usable and not result.issue:
                result = self._motion_feedback(
                    usable[self._selected_side], timestamp_ms, result, old_count
                )
        return result

    def _result(self, phase, side=None, *, issue=""):
        phase = phase.replace("复核试测", "基本计数").replace("复核动作", "起坐动作")
        if not self.motion_standards:
            issue = issue or self._frame_form_issue
            phase = (
                phase.replace("请回到初始低位", "请回落后继续")
                .replace("请保持低位姿势", "正在识别动作")
                .replace("已就位，请坐起", "已就位，请开始动作")
                .replace("已记录动作，请重新躺下", "已记录动作，请回落后继续")
                .replace("请恢复姿势并重新躺稳", "请恢复姿势后继续")
                .replace("肩背和臀部回落、脚部落地", "身体保持稳定、脚部落地")
            )
        return CountResult(
            self.count, phase, None if side is None else side.torso_angle, issue=issue
        )


IDENTITY_FRAME_GAP = 0.75
# The athlete can slide along the mat during a continuous attempt.
IDENTITY_ANCHOR_LIMITS = (1.45, 1.55, 1.50)
IDENTITY_BODY_LIMITS = (0.45, 0.8, 0.85)
IDENTITY_STEP_LIMITS = (0.65, 0.8, 0.85)
IDENTITY_RETURN_LIMITS = (0.38, 0.65, 0.75)
IDENTITY_NEAR_HIP_LIMITS = (0.85, float("inf"), float("inf"))
IDENTITY_AMBIGUITY = 0.2
IDENTITY_OVERLAP_SECONDS = 0.06
# 初次就位时排除髋膝几乎重叠的伪骨架。投影缩短但仍可区分的腿，
# 需要经过普通就位确认，避免同步开测后被一帧异常检测立即锁定。
READY_MIN_THIGH_RATIO = 0.35
READY_CLEAR_THIGH_RATIO = 0.65
IDENTITY_OVERLAP_RECOVERY_SECONDS = 0.10


class FullFrameTracker:
    """Select one ready athlete and hold their identity throughout the attempt."""

    def __init__(self, form=None):
        self._form = form or BasicMotionCounter()
        self.reset()

    def reset(self):
        self._locked = False
        self._ready = False
        self._ready_since = None
        self._ready_conflict = False
        self._last_at = None
        self._anchor = None
        self._last_low = None
        self._last = None
        self._scale = 1.0
        self._bystanders = []
        self._missing = False
        self._needs_low = False
        self._overlap_since = None

    def lock(self):
        if not self._ready or self._locked:
            return False
        self._locked = True
        self._ready = False
        # Keep the first locked low fixed while the counter updates motion references.
        self._anchor = self._last_low = self._last
        return True

    def confirm_low(self, pose):
        """Remember the tracked athlete's latest low confirmed by the counter."""
        self._last_low = support_points(pose)

    def _uncertain(self, reason="暂时无法确认运动员，暂停计数。请回到原位躺稳"):
        self._needs_low = True
        self._overlap_since = None
        return TrackingResult(reason=reason, identity_uncertain=True)

    def _missing_measurement(self):
        self._missing = True
        return TrackingResult(reason="关键点暂时不清楚，暂停计数。请让肩、髋、膝入镜")

    def _matches_bystander(self, points, previous):
        for bystander in self._bystanders:
            distance = support_distance(points, bystander, self._scale, IDENTITY_STEP_LIMITS)
            if distance is not None and distance <= previous and distance < IDENTITY_AMBIGUITY:
                return True
        return False

    def _observe_locked(self, candidates, now):
        gap = BRIEF_LOSS_MS / 1000 if self._missing else IDENTITY_FRAME_GAP
        overlap = self._overlap_since
        interrupted = now - self._last_at > gap or (
            overlap is not None and now >= overlap + IDENTITY_OVERLAP_RECOVERY_SECONDS
        )
        if interrupted:
            self._needs_low = True
        reference = self._last_low if self._needs_low else self._last
        reference_limits = IDENTITY_RETURN_LIMITS if self._needs_low else IDENTITY_STEP_LIMITS
        matches = []
        for pose, points in candidates:
            anchor = support_distance(points, self._anchor, self._scale, IDENTITY_ANCHOR_LIMITS)
            body = support_distance(
                points, self._anchor, self._scale, IDENTITY_BODY_LIMITS, align_hips=True
            )
            previous = support_distance(points, reference, self._scale, reference_limits)
            if anchor is not None and body is not None and previous is not None:
                matches.append((previous + body * 0.25, previous, pose, points))
        matches.sort(key=lambda match: match[0])
        if not matches:
            if self._needs_low or len(candidates) > 1:
                return self._uncertain()
            if candidates:
                points = candidates[0][1]
                nearby = support_distance(points, self._last, self._scale, IDENTITY_NEAR_HIP_LIMITS)
                if nearby is None or self._matches_bystander(points, nearby):
                    return self._uncertain()
                # An isolated joint jump on a nearby pose can be a model error.
            return self._missing_measurement()
        score, previous, pose, points = matches[0]
        if len(matches) > 1 and matches[1][0] - score < IDENTITY_AMBIGUITY:
            if self._needs_low:
                return self._uncertain("运动员与旁人位置过近，暂停计数。请回到原位躺稳")
            if overlap is None:
                self._overlap_since = now
            # 误检的第二条骨架可能连续出现数帧。按实际时长等待，期间不提交姿态；
            # 恢复时仍要求唯一且与歧义前的下肢位置连续。
            return TrackingResult(reason="运动员与旁人位置过近，暂停确认动作")
        if self._matches_bystander(points, previous) or (
            overlap is not None and not interrupted and previous >= IDENTITY_AMBIGUITY
        ):
            return self._uncertain()
        if not self._form.has_measurement(pose):
            if self._needs_low:
                return self._uncertain()
            return self._missing_measurement()
        if self._needs_low and not self._form.can_start(pose):
            return self._uncertain()
        self._missing = self._needs_low = False
        self._overlap_since = None
        self._last, self._last_at = points, now
        self._bystanders = [other for other_pose, other in candidates if other_pose is not pose]
        return TrackingResult(landmarks=pose, identity_uncertain=interrupted)

    def observe(self, poses, now, *, wait_for_low: bool = True):
        candidates = [(pose, support_points(pose)) for pose in poses]
        candidates = [(pose, points) for pose, points in candidates if any(points[0])]
        if self._locked:
            return self._observe_locked(candidates, now)

        self._ready = False
        prep_prompt = "请在垫上做好准备，让肩、髋、膝清晰入镜"
        ready = []
        for pose, points in candidates:
            if not self._form.can_start(pose):
                continue
            sides = self._form._usable(pose)
            side = sides[self._form._choose(sides)]
            thigh_ratio = hypot(side.knee.x - side.hip.x, side.knee.y - side.hip.y)
            thigh_ratio /= side.torso_length
            if thigh_ratio >= READY_MIN_THIGH_RATIO:
                ready.append((pose, points, thigh_ratio))
        if len(ready) != 1:
            self._ready_since = None
            if ready:
                self._ready_conflict = True
                return TrackingResult(reason="有多名人员处于准备姿势，请仅一名运动员就位")
            if len(candidates) == 1:
                pose, _ = candidates[0]
                reason = self._form.readiness_issue(pose)
                if reason:
                    return TrackingResult(landmarks=pose, reason=reason)
            return TrackingResult(reason=prep_prompt)

        pose, points, thigh_ratio = ready[0]
        shortened_thigh = thigh_ratio < READY_CLEAR_THIGH_RATIO
        sample_gap = MAX_SAMPLE_GAP if shortened_thigh else IDENTITY_FRAME_GAP
        if (
            self._ready_since is None
            or now - self._last_at > sample_gap
            or support_distance(points, self._anchor, self._scale, IDENTITY_RETURN_LIMITS) is None
        ):
            self._ready_since = now
            self._anchor = points
            self._scale = max(
                max(side.torso_length, hypot(side.hip.x - side.knee.x, side.hip.y - side.knee.y))
                for side in self._form._usable(pose).values()
            )
        self._last, self._last_at = points, now
        self._bystanders = [other for other_pose, other in candidates if other_pose is not pose]
        # A candidate that briefly remains after conflicting lows cannot
        # immediately become the identity for the entire timed attempt.
        requires_stable_low = wait_for_low or shortened_thigh
        hold = BASIC_READY_SECONDS if requires_stable_low else IDENTITY_OVERLAP_SECONDS
        self._ready = (not requires_stable_low and not self._ready_conflict) or (
            now - self._ready_since >= hold
        )
        if shortened_thigh and not self._ready:
            return TrackingResult(reason=prep_prompt)
        return TrackingResult(
            landmarks=pose,
            ready=self._ready,
            reason="" if self._ready else "已识别运动员，请稍等开测",
        )
