"""在原录像时间轴上配对单人跳跃和绳体过脚证据。"""

from collections import deque
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from statistics import median

import numpy as np

from sport_vision.exercises.jump_rope import (
    JumpRopeCounter,
    JumpRopePose,
    JumpRopeResult,
    RopePassage as TimedPassage,
)
from sport_vision.exercises.situp_counter import Landmark
from sport_vision.media.playback import VideoFrame, VideoPlayback
from sport_vision.vision.jump_rope import (
    MAX_FRAME_GAP_MS,
    MAX_PHASE_GAP_MS,
    Facing,
    Point,
    RopePassage,
    RopePassageDetector,
)
from sport_vision.vision.pose import create_detector, detect_poses


CALIBRATION_MS = 1000
_ROPE_PREROLL_MS = 180
_VISIBILITY = 0.50
FindPoses = Callable[[np.ndarray, int], Sequence[Sequence[Landmark]]]


@dataclass(frozen=True)
class ObservationGap:
    start_ms: int
    end_ms: int
    reason: str


@dataclass(frozen=True)
class JumpRopeAnalysis:
    """事件时间相对开测时刻，和 start_video_ms 相加可跳回原录像。"""

    start_video_ms: int
    duration_ms: int
    observed_until_ms: int
    frames: int
    pose_frames: int
    max_frame_gap_ms: int
    result: JumpRopeResult
    observation_gaps: tuple[ObservationGap, ...]
    rope_passages: tuple[RopePassage, ...]


@dataclass(frozen=True)
class JumpRopeBody:
    hip_x: float
    hip_y: float
    shoulder_y: float
    feet_x: float
    left_sole: float
    right_sole: float

    @property
    def sole_y(self) -> float:
        return max(self.left_sole, self.right_sole)


@dataclass(frozen=True)
class StandingCalibration:
    hip_x: float
    hip_y: float
    floor_y: float
    left_sole: float
    right_sole: float
    body_scale: float
    torso_scale: float

    def measure(self, body: JumpRopeBody | None, timestamp_ms: int) -> JumpRopePose:
        if body is None or abs(body.hip_x - self.hip_x) > 0.25 * self.body_scale:
            return JumpRopePose(timestamp_ms, None, None)
        hip = (self.hip_y - body.hip_y) / self.body_scale
        feet = min(self.left_sole - body.left_sole, self.right_sole - body.right_sole)
        return JumpRopePose(timestamp_ms, hip, feet / self.body_scale)


def body_from_poses(poses: Sequence[Sequence[Landmark]]) -> JumpRopeBody | None:
    if len(poses) != 1 or len(poses[0]) < 33:
        return None
    pose = poses[0]
    points = [pose[index] for index in (11, 12, 23, 24, 29, 30, 31, 32)]
    if any(
        not all(isfinite(value) for value in (point.x, point.y, point.visibility))
        or point.visibility < _VISIBILITY
        for point in points
    ):
        return None
    ls, rs, lh, rh, left_heel, right_heel, left_toe, right_toe = points
    return JumpRopeBody(
        hip_x=(lh.x + rh.x) / 2,
        hip_y=(lh.y + rh.y) / 2,
        shoulder_y=(ls.y + rs.y) / 2,
        feet_x=(left_heel.x + right_heel.x + left_toe.x + right_toe.x) / 4,
        left_sole=max(left_heel.y, left_toe.y),
        right_sole=max(right_heel.y, right_toe.y),
    )


def calibrate_standing(samples: list[tuple[int, JumpRopeBody]]) -> StandingCalibration:
    if len(samples) < 6 or samples[-1][0] - samples[0][0] < CALIBRATION_MS // 2:
        raise ValueError("站姿校准失败，请让一人全身入镜，并在开测前保持站立约一秒。")
    bodies = [body for _, body in samples]
    hip_x = median(body.hip_x for body in bodies)
    hip_y = median(body.hip_y for body in bodies)
    shoulder_y = median(body.shoulder_y for body in bodies)
    left_sole = median(body.left_sole for body in bodies)
    right_sole = median(body.right_sole for body in bodies)
    floor_y = max(left_sole, right_sole)
    body_scale = floor_y - shoulder_y
    torso_scale = hip_y - shoulder_y
    if torso_scale < 30 or floor_y - hip_y < torso_scale * 0.55:
        raise ValueError("站姿校准失败，请站直并让肩部、髋部和双脚在画面中清晰可见。")
    for attr in ("hip_x", "hip_y", "left_sole", "right_sole"):
        values = [getattr(body, attr) for body in bodies]
        if max(values) - min(values) > 0.05 * body_scale:
            raise ValueError("站姿校准时检测到移动，请调整开测时间并预留约一秒静止站立。")
    return StandingCalibration(
        hip_x, hip_y, floor_y, left_sole, right_sole, body_scale, torso_scale
    )


class JumpRopeScoring:
    """将实时原始画面和异步姿态结果按采集时间配对。"""

    def __init__(self, standing: StandingCalibration, facing: Facing, hue: int):
        self._standing = standing
        self._rope = RopePassageDetector(
            floor_y=standing.floor_y, scale_px=standing.torso_scale, facing=facing, rope_hue=hue
        )
        self.counter = JumpRopeCounter()
        self._frames: deque[tuple[int, np.ndarray]] = deque()
        self._last_pose: tuple[int, Point | None] | None = None
        self._last_frame: int | None = None

    def has_foot_view(self, image: np.ndarray, body: JumpRopeBody) -> bool:
        return self._rope.has_foot_view(image, (body.feet_x, body.sole_y))

    def add_frame(self, timestamp: int, image: np.ndarray) -> None:
        if self._last_frame is not None and timestamp >= 0:
            if timestamp - self._last_frame > MAX_FRAME_GAP_MS:
                self.counter.report_issue("过绳画面间隔过长")
        self._last_frame = timestamp
        self._frames.append((timestamp, image))
        limit = max(2, min(32, (64 * 1024 * 1024) // image.nbytes))
        if len(self._frames) > limit:
            dropped, _ = self._frames.popleft()
            if dropped >= 0:
                self.counter.report_issue("姿态识别来不及覆盖部分过绳画面")

    def add_pose(self, timestamp: int, body: JumpRopeBody | None) -> None:
        sample = self._standing.measure(body, timestamp)
        self.counter.observe_pose(sample)
        feet = (
            (body.feet_x, body.sole_y)
            if body is not None and sample.foot_height is not None
            else None
        )
        previous = self._last_pose
        while self._frames and self._frames[0][0] <= timestamp:
            frame_ms, image = self._frames.popleft()
            # Only use actual or interpolated shoe positions bracketed by two valid poses.
            position = feet if frame_ms == timestamp else None
            if previous is not None and feet is not None and frame_ms < timestamp:
                prior_ms, prior_feet = previous
                span = timestamp - prior_ms
                if prior_feet is not None and prior_ms < frame_ms and span <= MAX_FRAME_GAP_MS:
                    ratio = (frame_ms - prior_ms) / span
                    position = (
                        prior_feet[0] + ratio * (feet[0] - prior_feet[0]),
                        prior_feet[1] + ratio * (feet[1] - prior_feet[1]),
                    )
            passage = self._rope.observe(image, frame_ms, position)
            if passage is not None and passage.under_ms >= 0:
                self.counter.observe_rope(TimedPassage(passage.under_ms))
        self._last_pose = timestamp, feet

    def advance(self, timestamp: int, cutoff: int) -> JumpRopeResult:
        # The behind-foot frame may arrive after the actual crossing time.
        return self.counter.advance(min(timestamp - MAX_PHASE_GAP_MS, cutoff - 1))


def analyze_frames(
    frames: Iterable[VideoFrame],
    find_poses: FindPoses,
    *,
    start_video_ms: int,
    duration_ms: int,
    facing: Facing,
    rope_hue: int = 60,
) -> JumpRopeAnalysis:
    if start_video_ms < CALIBRATION_MS or duration_ms <= 0:
        raise ValueError("开测前至少需要一秒站姿录像，计数时长必须大于零。")

    counter = JumpRopeCounter()
    calibration: list[tuple[int, JumpRopeBody]] = []
    previous_video_ms = last_scored_ms = missing_pose_since = None
    standing = rope = None
    passages: list[RopePassage] = []
    gaps: list[ObservationGap] = []
    frames_in_window = pose_frames = max_gap = 0
    for video_time, frame in frames:
        video_ms = round(video_time * 1000)
        timestamp = video_ms - start_video_ms
        if timestamp < -CALIBRATION_MS:
            continue
        if timestamp > duration_ms + counter.config.max_airborne_ms:
            break
        if previous_video_ms is not None and video_ms <= previous_video_ms:
            continue
        frame_gap = video_ms - previous_video_ms if previous_video_ms is not None else 0
        previous_video_ms = video_ms
        body = body_from_poses(find_poses(frame, video_ms))

        if timestamp < -_ROPE_PREROLL_MS:
            if body is not None:
                calibration.append((timestamp, body))
            continue
        if standing is None:
            standing = calibrate_standing(calibration)
            rope = RopePassageDetector(
                floor_y=standing.floor_y,
                scale_px=standing.torso_scale,
                facing=facing,
                rope_hue=rope_hue,
            )
            before, resting = calibration[-1]
            counter.observe_pose(standing.measure(resting, before))

        sample = standing.measure(body, timestamp)
        counter.observe_pose(sample)
        feet = (
            (body.feet_x, body.sole_y)
            if body is not None and sample.foot_height is not None
            else None
        )
        passage = rope.observe(frame, timestamp, feet)
        if passage is not None and passage.under_ms >= 0:
            counter.observe_rope(TimedPassage(passage.under_ms))
            if passage.under_ms < duration_ms:
                passages.append(passage)

        if 0 <= timestamp < duration_ms:
            last_scored_ms = timestamp
            frames_in_window += 1
            if sample.foot_height is None:
                if missing_pose_since is None:
                    missing_pose_since = timestamp
            else:
                pose_frames += 1
                if missing_pose_since is not None:
                    gaps.append(ObservationGap(missing_pose_since, timestamp, "人体关键点不可用"))
                    missing_pose_since = None
            gap = max(frame_gap, timestamp if frames_in_window == 1 else 0)
            max_gap = max(max_gap, gap)
            if gap > MAX_FRAME_GAP_MS:
                reason = "过绳画面间隔过长"
                gaps.append(ObservationGap(max(0, timestamp - gap), timestamp, reason))
                counter.report_issue(reason)

    if last_scored_ms is None:
        raise ValueError("录像中没有开测时刻之后的计分画面。")
    if missing_pose_since is not None:
        end = min(duration_ms, last_scored_ms + 1)
        gaps.append(ObservationGap(missing_pose_since, end, "人体关键点不可用"))
    if duration_ms - last_scored_ms > MAX_FRAME_GAP_MS:
        reason = "录像计分画面提前结束"
        gaps.append(ObservationGap(last_scored_ms, duration_ms, reason))
        counter.report_issue(reason)
    return JumpRopeAnalysis(
        start_video_ms=start_video_ms,
        duration_ms=duration_ms,
        observed_until_ms=last_scored_ms,
        frames=frames_in_window,
        pose_frames=pose_frames,
        max_frame_gap_ms=max_gap,
        result=counter.finish(duration_ms),
        observation_gaps=tuple(sorted(gaps, key=lambda gap: gap.start_ms)),
        rope_passages=tuple(passages),
    )


def analyze_video(
    video: Path,
    model: Path,
    *,
    start_video_ms: int,
    duration_ms: int,
    facing: Facing,
    rope_hue: int = 60,
) -> JumpRopeAnalysis:
    if not model.is_file():
        raise ValueError("找不到人体姿态模型，请检查模型文件路径。")
    # 请求第二个人体候选，避免多人入镜时悄悄切换到另一个人。
    with VideoPlayback(video) as playback, create_detector(model, num_poses=2) as detector:
        duration = playback.metadata["duration"]
        if duration > 0 and start_video_ms / 1000 >= duration:
            raise ValueError("开测时间超出了录像时长。")
        first = playback.seek(max(0, start_video_ms - CALIBRATION_MS) / 1000)

        def frames():
            yield first
            while (frame := playback.next_frame()) is not None:
                yield frame

        return analyze_frames(
            frames(),
            lambda frame, timestamp: detect_poses(detector, frame, timestamp),
            start_video_ms=start_video_ms,
            duration_ms=duration_ms,
            facing=facing,
            rope_hue=rope_hue,
        )
