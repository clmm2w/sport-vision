"""离线复用真实测试状态机，核对每个标注动作而不仅是最终总数。"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from math import isfinite

from sport_vision.application.situp_camera import CameraAttempt
from sport_vision.exercises.situp_counter import Landmark


@dataclass(frozen=True)
class ReplaySample:
    captured_at: float
    observed_at: float
    video_seconds: float
    poses: Sequence[Sequence[Landmark]]


@dataclass(frozen=True)
class CountEvent:
    captured_at: float
    video_seconds: float
    count: int


def check_cycles(
    events: Sequence[CountEvent], windows: Sequence[Sequence[float]], final_count: int
) -> dict[str, object]:
    """每个人工标注的起落窗口必须且只能增加一次，窗口之外不能增加。"""
    previous_end = float("-inf")
    for window in windows:
        if (
            len(window) != 2
            or not all(isfinite(value) for value in window)
            or window[0] >= window[1]
            or window[0] < previous_end
        ):
            raise ValueError("人工动作时间窗口必须有效、顺序排列且互不重叠。")
        previous_end = window[1]
    hits = [[] for _ in windows]
    outside = []
    for event in events:
        for index, (start, end) in enumerate(windows):
            if start <= event.captured_at < end:
                hits[index].append(event.video_seconds)
                break
        else:
            outside.append(event.video_seconds)
    missing = [index + 1 for index, values in enumerate(hits) if not values]
    repeated = [index + 1 for index, values in enumerate(hits) if len(values) > 1]
    return dict(
        passed=(
            final_count == len(windows)
            and len(events) == len(windows)
            and not missing
            and not repeated
            and not outside
        ),
        expected_count=len(windows),
        actual_count=final_count,
        missing_cycles=missing,
        repeated_cycles=repeated,
        outside_cycles=outside,
        cycle_video_seconds=hits,
    )


def replay_samples(
    samples: Iterable[ReplaySample], start_at: float
) -> tuple[int, list[CountEvent]]:
    """按原捕获时刻和共同截止重放，不连接相机、不写成绩库、不发语音。"""
    if not isfinite(start_at):
        raise ValueError("重放开始时刻必须是有限数值。")
    attempt = CameraAttempt(prep_seconds=0, basic_mode=True)
    armed = False
    started = False
    events = []
    count = 0
    for sample in samples:
        if not started:
            attempt.start(min(sample.captured_at, start_at) - 0.1)
            attempt.start_allowed = False
            started = True
        if not armed and sample.observed_at >= start_at - 0.1:
            attempt.start_synchronised(start_at, start_at - 0.001, require_ready=False)
            armed = True
        state = attempt.update(sample.poses, sample.captured_at, sample.observed_at)
        if state.result.count > count:
            count = state.result.count
            events.append(CountEvent(sample.captured_at, sample.video_seconds, count))
    if not armed:
        raise ValueError("录像缺少开始时刻之后的观测，无法验证本轮。")
    state = attempt.snapshot(start_at + 60, finalize=True)
    return state.result.count, events
