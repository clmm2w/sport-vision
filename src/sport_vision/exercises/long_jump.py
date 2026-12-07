"""从离线脚部轨迹定位立定跳远的候选关键帧。"""

from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from statistics import median


@dataclass(frozen=True)
class JumpFoot:
    """画面中按场地尺度归一化的脚部位置，纵向和向上为正。"""

    forward: float
    height: float
    confidence: float
    at_start: bool
    heel: tuple[float, float] | None = None
    toe: tuple[float, float] | None = None
    pose_index: int | None = None


@dataclass(frozen=True)
class JumpObservation:
    frame_index: int
    time: float
    feet: tuple[JumpFoot, ...]


@dataclass(frozen=True)
class JumpAttempt:
    takeoff: JumpObservation
    landing: JumpObservation | None
    landing_foot: JumpFoot | None = field(default=None, compare=False)


PREPARATION_WINDOW = 0.54
PREPARATION_MAX_AGE = 0.36
PREPARATION_MAX_GAP = 0.20
FLIGHT_CONFIRM_WINDOW = 0.20
EARLIEST_LANDING = 0.17
LATEST_LANDING = 0.70
LANDING_CONFIRM_WINDOW = 0.24
MAX_VISIBILITY_GAP = 0.18
MIN_FLIGHT_CONFIDENCE = 0.57
MIN_PREPARATION_CONFIDENCE = 0.68
MIN_LANDING_CONFIDENCE = 0.70


def _near(first: JumpFoot, second: JumpFoot) -> bool:
    return abs(first.forward - second.forward) <= 10 and abs(first.height - second.height) <= 10


def _start_position(recent: Sequence[JumpObservation], time: float) -> tuple[float, float] | None:
    ready = []
    for frame in recent:
        feet = [
            foot
            for foot in frame.feet
            if foot.at_start and foot.confidence >= MIN_PREPARATION_CONFIDENCE
        ]
        if feet:
            ready.append((frame.time, min(feet, key=lambda foot: (foot.height, -foot.confidence))))
    pairs = [
        (left, right)
        for left, right in pairwise(ready)
        if right[0] - left[0] <= PREPARATION_MAX_GAP and _near(left[1], right[1])
    ]
    if not pairs or time - pairs[-1][1][0] > PREPARATION_MAX_AGE:
        return None
    stable = [foot for pair in pairs for _, foot in pair]
    return median(foot.forward for foot in stable), median(foot.height for foot in stable)


def _lifted_foot(frame: JumpObservation, forward: float, height: float) -> JumpFoot | None:
    # 一只脚仍留在原来的位置时，另一只脚抬起可能只是预摆或调整站姿。
    if any(
        foot.at_start
        and foot.confidence >= MIN_PREPARATION_CONFIDENCE
        and abs(foot.forward - forward) <= 10
        and abs(foot.height - height) <= 8
        for foot in frame.feet
    ):
        return None
    return next(
        (
            foot
            for foot in frame.feet
            if foot.confidence >= MIN_FLIGHT_CONFIDENCE
            and 7.5 <= foot.forward - forward <= 65
            and 9.5 <= foot.height - height <= 42
        ),
        None,
    )


def _landing_frame(
    following: Sequence[JumpObservation], takeoff: float, forward: float, height: float
) -> tuple[JumpObservation, JumpFoot] | None:
    for index, frame in enumerate(following):
        if not EARLIEST_LANDING <= frame.time - takeoff <= LATEST_LANDING:
            continue
        followup = following[index + 1 : index + 4]
        for foot in frame.feet:
            if (
                foot.confidence >= MIN_LANDING_CONFIDENCE
                and foot.forward - forward >= 32
                and -18 <= foot.height - height <= 5.5
                and any(
                    other.time - frame.time <= LANDING_CONFIRM_WINDOW
                    and any(point.confidence >= 0.66 and _near(foot, point) for point in other.feet)
                    for other in followup
                )
            ):
                return frame, foot
    return None


def _landing_visible(
    following: Sequence[JumpObservation], start: float, end: float, forward: float, height: float
) -> bool:
    times = [start]
    times.extend(
        frame.time
        for frame in following
        if frame.time < end
        and any(
            foot.confidence >= MIN_FLIGHT_CONFIDENCE
            and foot.forward >= forward - 10
            and -18 <= foot.height - height <= 42
            for foot in frame.feet
        )
    )
    times.append(end)
    return all(later - earlier <= MAX_VISIBILITY_GAP for earlier, later in pairwise(times))


def _visible_descent(
    following: Sequence[JumpObservation], contact: tuple[JumpObservation, JumpFoot], height: float
) -> bool:
    landing, landed = contact
    elevated = [
        (frame.time, foot)
        for frame in following
        if 0 < landing.time - frame.time <= MAX_VISIBILITY_GAP
        for foot in frame.feet
        if foot.confidence >= MIN_LANDING_CONFIDENCE
        and -8 <= landed.forward - foot.forward <= 65
        and 8 <= foot.height - height <= 42
    ]
    return any(
        earlier_time < later_time
        and landing.time - later_time <= 0.10
        and later.forward >= earlier.forward - 5
        and earlier.height - later.height >= 6
        for earlier_time, earlier in elevated
        for later_time, later in elevated
    )


def _resumed_preparation(
    following: Sequence[JumpObservation], takeoff: float, forward: float, height: float
) -> bool:
    return (
        sum(
            any(
                foot.at_start
                and foot.confidence >= MIN_PREPARATION_CONFIDENCE
                and abs(foot.forward - forward) <= 10
                and abs(foot.height - height) <= 20
                for foot in frame.feet
            )
            for frame in following
            if frame.time - takeoff <= 0.32
        )
        >= 2
    )


def detect_jumps(observations: Iterable[JumpObservation]) -> list[JumpAttempt]:
    """返回按时间排列的试跳。证据中断的试跳留待人工确认。"""
    frames = list(observations)
    times = [frame.time for frame in frames]
    attempts = []
    skip_until = float("-inf")
    for index, frame in enumerate(frames):
        if frame.time < skip_until:
            continue
        first = bisect_left(times, frame.time - PREPARATION_WINDOW, 0, index)
        baseline = _start_position(frames[first:index], frame.time)
        if baseline is None:
            continue
        forward, height = baseline
        lifted = _lifted_foot(frame, forward, height)
        if lifted is None:
            continue

        deadline = frame.time + LATEST_LANDING
        last = bisect_right(times, deadline + LANDING_CONFIRM_WINDOW, index + 1)
        following = frames[index + 1 : last]
        airborne = any(
            other.time - frame.time <= FLIGHT_CONFIRM_WINDOW
            and (foot := _lifted_foot(other, forward, height)) is not None
            and foot.forward >= lifted.forward - 8
            for other in following
        )
        contact = _landing_frame(following, frame.time, forward, height)
        landing = contact[0] if contact is not None else None
        end = landing.time if landing is not None else deadline
        visible = _landing_visible(following, frame.time, end, forward, height)
        # 腾空前段允许漏点，但要看见触地前脚部连续下降，且落地后位置稳定。
        descent = contact is not None and _visible_descent(following, contact, height)
        if (
            not airborne
            and not descent
            and _resumed_preparation(following, frame.time, forward, height)
        ):
            continue
        if airborne or contact is not None or not visible:
            if contact is not None and ((airborne and visible) or descent):
                attempts.append(JumpAttempt(frame, *contact))
            else:
                attempts.append(JumpAttempt(frame, None))
            skip_until = deadline
    return attempts
