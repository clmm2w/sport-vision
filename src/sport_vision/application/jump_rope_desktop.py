"""单机位跳绳的站姿校准、倒数和计分时钟。"""

from collections import deque
from collections.abc import Sequence
from statistics import median

import numpy as np

from sport_vision.application.jump_rope import (
    CALIBRATION_MS,
    JumpRopeBody,
    JumpRopeScoring,
    StandingCalibration,
    body_from_poses,
    calibrate_standing,
)
from sport_vision.exercises.jump_rope import JumpRopeConfig, JumpRopeResult
from sport_vision.exercises.situp_counter import Landmark
from sport_vision.vision.jump_rope import MAX_FRAME_GAP_MS, Facing
from sport_vision.vision.jump_rope_setup import detect_facing, detect_rope_hue


ROUND_SECONDS = 60
COUNTDOWN_SECONDS = 3
POST_CUTOFF_SECONDS = JumpRopeConfig().max_airborne_ms / 1000
DRAIN_SECONDS = 0.65
_STANDING_FRESH_MS = 250
_STANDING_WINDOW_MS = CALIBRATION_MS * 4 // 5
_SETUP_SAMPLE_MS = 100
_SETUP_AGREEMENT = 4
_HUE_AGREEMENT = 6
_WAITING = "请手持跳绳侧身站稳，让全身和脚下地面入镜"
_FRAME_GAP = "摄像头画面不连贯，请检查连接或提高帧率"
_POSE_GAP = "姿态识别不连贯，请检查取景和识别速度"
_FOOT_VIEW = "脚下取景不足，请让鞋底、地面和脚前脚后留在画面内"
_FACING_UNCLEAR = "未识别到朝向，请侧身站稳，让鞋尖清晰入镜"
_FACING_CHANGED = "朝向已改变，请保持侧身站立"
_HUE_UNCLEAR = "未识别到绳色，请让绳身垂到脚边，与衣物和背景分开"


class JumpRopeSession:
    """在控制线程协调原始画面与推理结果，按单调时钟统计一分钟。"""

    def __init__(self, *, facing: Facing | None = None, rope_hue: int | None = None) -> None:
        self._validate_setup(facing, rope_hue)
        self._facing = facing
        self._rope_hue = rope_hue
        self.phase = "waiting"
        self.feedback = _WAITING
        self.reason = ""
        self.started_at: float | None = None
        self.deadline: float | None = None
        self._start_ms: int | None = None
        self._cutoff_ms: int | None = None
        self._last_pose_ms: int | None = None
        self._last_frame_ms: int | None = None
        self._frame_run_since_ms: int | None = None
        self._latest_image: np.ndarray | None = None
        self._standing: StandingCalibration | None = None
        self._setup_samples: deque[tuple[int, Facing | None, int | None]] = deque(maxlen=5)
        self._detected_facing: Facing | None = None
        self._detected_rope_hue: int | None = None
        self._scoring: JumpRopeScoring | None = None
        self._result: JumpRopeResult | None = None
        self._samples: deque[tuple[int, JumpRopeBody]] = deque()
        self._issues: dict[str, None] = {}
        self._camera_invalid = False
        self._saw_scoring_frame = False

    @staticmethod
    def _validate_setup(facing: Facing | None, rope_hue: int | None) -> None:
        if facing not in (None, "left", "right"):
            raise ValueError("请选择受测者在画面中的面朝方向。")
        if rope_hue is not None and (type(rope_hue) is not int or not 0 <= rope_hue <= 179):
            raise ValueError("绳体色相必须在 0 至 179 之间。")

    @property
    def facing(self) -> Facing | None:
        return self._facing

    @property
    def rope_hue(self) -> int | None:
        return self._rope_hue

    @property
    def detected_facing(self) -> Facing | None:
        return self._detected_facing

    @property
    def detected_rope_hue(self) -> int | None:
        return self._detected_rope_hue

    def configure(self, *, facing: Facing | None, rope_hue: int | None) -> None:
        if self.phase != "waiting":
            raise ValueError("只能在开测确认阶段修改测试者朝向和绳色。")
        self._validate_setup(facing, rope_hue)
        if (self._facing, self._rope_hue) != (facing, rope_hue):
            self._facing, self._rope_hue = facing, rope_hue
            self._reset_preparation()

    @property
    def result(self) -> JumpRopeResult | None:
        return self._scoring.counter.result if self._scoring is not None else self._result

    @property
    def count(self) -> int:
        result = self.result
        return result.count if result is not None else 0

    @property
    def reviews(self) -> tuple[str, ...]:
        result = self.result
        scoring_reasons = result.review_reasons if result is not None else ()
        return tuple(dict.fromkeys((*self._issues, *scoring_reasons)))

    def review(self, reason: str) -> None:
        if reason := reason.strip():
            self._issues.setdefault(reason, None)

    def remaining(self, now: float) -> int:
        if self.phase == "finished":
            return 0
        target = self._start_ms if self.phase == "prep" else self._cutoff_ms
        if target is None:
            return ROUND_SECONDS
        return max(0, (target - round(now * 1000) + 999) // 1000)

    def elapsed(self, now: float) -> float:
        if self.started_at is None:
            return 0.0
        until = (
            self._cutoff_ms if self.phase == "finished" else min(self._cutoff_ms, round(now * 1000))
        )
        return max(0, until - self._start_ms) / 1000

    def _restart_standing(self, feedback: str) -> None:
        self._start_ms = self._cutoff_ms = None
        self._scoring = self._standing = None
        self._samples.clear()
        self._setup_samples.clear()
        self._detected_facing = self._detected_rope_hue = None
        self._saw_scoring_frame = False
        self.phase = "waiting"
        self.feedback = feedback

    def _reset_preparation(self, feedback: str = _WAITING) -> None:
        self._restart_standing(feedback)
        self._last_pose_ms = self._last_frame_ms = self._frame_run_since_ms = None
        self._latest_image = None

    def _pose_gap_feedback(self, timestamp: int) -> str:
        if (
            self.feedback == _FRAME_GAP
            and self._frame_run_since_ms is not None
            and timestamp - self._frame_run_since_ms < _STANDING_WINDOW_MS
        ):
            return _FRAME_GAP
        return _POSE_GAP

    def invalidate_camera(self) -> None:
        if self.phase == "finished":
            return
        if self.started_at is None:
            self._reset_preparation()
        else:
            self._camera_invalid = True
            self.review("摄像头画面已改变，后续画面无法沿用本轮站姿校准")
            self.feedback = "摄像头画面已改变，请复核本轮结果"

    def _observe_setup(
        self, timestamp: int, body: JumpRopeBody, pose: Sequence[Landmark], image: np.ndarray
    ) -> None:
        if self._facing is not None and self._rope_hue is not None:
            return
        if self._setup_samples and timestamp - self._setup_samples[-1][0] < _SETUP_SAMPLE_MS:
            return
        scale = body.hip_y - body.shoulder_y
        if scale < 30:
            return
        direction = detect_facing(pose, scale) if self._facing is None else None
        hue = None
        if self._rope_hue is None:
            hue = detect_rope_hue(
                image, feet=(body.feet_x, body.sole_y), floor_y=body.sole_y, scale_px=scale
            )
        self._setup_samples.append((timestamp, direction, hue))
        agreement = sum(value == direction for _, value, _ in self._setup_samples)
        self._detected_facing = direction if agreement >= _SETUP_AGREEMENT else None
        self._detected_rope_hue = None
        if hue is not None:
            # OpenCV 色相绕回零点，先按最新样本展开，再取相近样本的中值。
            offsets = [
                (value - hue + 90) % 180 - 90
                for _, _, value in self._setup_samples
                if value is not None
            ]
            matches = [offset for offset in offsets if abs(offset) <= _HUE_AGREEMENT]
            if len(matches) >= _SETUP_AGREEMENT:
                self._detected_rope_hue = (hue + round(median(matches))) % 180

    def _collect_standing(
        self,
        timestamp: int,
        body: JumpRopeBody | None,
        poses: Sequence[Sequence[Landmark]],
        image: np.ndarray | None,
        now: float,
    ) -> None:
        if body is None or image is None:
            self._restart_standing(_POSE_GAP)
            return
        self._observe_setup(timestamp, body, poses[0], image)
        self._samples.append((timestamp, body))
        while timestamp - self._samples[0][0] > CALIBRATION_MS:
            self._samples.popleft()
        if timestamp - max(self._samples[0][0], self._frame_run_since_ms) < _STANDING_WINDOW_MS:
            return
        try:
            standing = calibrate_standing(list(self._samples))
        except ValueError:
            self.feedback = _WAITING
            return
        facing = self._facing or self._detected_facing
        hue = self._rope_hue if self._rope_hue is not None else self._detected_rope_hue
        # 脚下取景与绳色和朝向无关，优先提示遮挡检测区域的边界问题。
        scorer = JumpRopeScoring(standing, facing or "right", hue if hue is not None else 0)
        if not scorer.has_foot_view(image, body):
            self.feedback = _FOOT_VIEW
            return
        if facing is None:
            self.feedback = _FACING_UNCLEAR
            return
        if hue is None:
            self.feedback = _HUE_UNCLEAR
            return
        self._standing = standing
        self._samples.clear()
        self._start_ms = round(now * 1000) + COUNTDOWN_SECONDS * 1000
        self._cutoff_ms = self._start_ms + ROUND_SECONDS * 1000
        self._scoring = scorer
        self._scoring.add_pose(timestamp - self._start_ms, body)
        self.phase = "prep"
        self.feedback = "请保持站立，等待开始"

    def _in_standing_position(self, body: JumpRopeBody | None) -> bool:
        standing = self._standing
        return body is not None and all(
            abs(getattr(body, name) - getattr(standing, name)) <= 0.05 * standing.body_scale
            for name in ("hip_x", "hip_y", "left_sole", "right_sole")
        )

    def advance_preparation(self, now: float) -> bool:
        if self.phase not in ("waiting", "prep") or self._last_frame_ms is None:
            return False
        timestamp = round(now * 1000)
        if timestamp - self._last_frame_ms > _STANDING_FRESH_MS:
            self._restart_standing(_FRAME_GAP)
            return False
        last_pose_ms = (
            self._last_pose_ms if self._last_pose_ms is not None else self._frame_run_since_ms
        )
        if timestamp - last_pose_ms > _STANDING_FRESH_MS:
            self._restart_standing(self._pose_gap_feedback(timestamp))
            return False
        if self.phase != "prep" or timestamp < self._start_ms:
            return False
        self.started_at = self._start_ms / 1000
        self.deadline = self._cutoff_ms / 1000
        self._latest_image = None
        self.phase = "running"
        self.feedback = "测试进行中"
        return True

    def accepts_frame(self, captured_at: float) -> bool:
        return (
            self.phase != "finished"
            and not self._camera_invalid
            and (
                self._cutoff_ms is None
                or round(captured_at * 1000) < self._cutoff_ms + round(POST_CUTOFF_SECONDS * 1000)
            )
        )

    def add_frame(self, captured_at: float, image: np.ndarray) -> None:
        if not self.accepts_frame(captured_at):
            return
        timestamp = round(captured_at * 1000)
        previous = self._last_frame_ms
        if previous is not None and timestamp <= previous:
            return
        self._last_frame_ms = timestamp
        if self.started_at is None:
            self._latest_image = image
            if previous is None:
                self._frame_run_since_ms = timestamp
            elif timestamp - previous > MAX_FRAME_GAP_MS:
                self._frame_run_since_ms = timestamp
                self._restart_standing(_FRAME_GAP)
        if self._scoring is not None:
            if self._start_ms <= timestamp < self._cutoff_ms:
                self._saw_scoring_frame = True
            self._scoring.add_frame(timestamp - self._start_ms, image)

    def add_pose(
        self,
        captured_at: float,
        poses: Sequence[Sequence[Landmark]],
        now: float,
        *,
        image: np.ndarray | None = None,
    ) -> None:
        if not self.accepts_frame(captured_at):
            return
        timestamp = round(captured_at * 1000)
        body = body_from_poses(poses)
        previous = self._last_pose_ms
        if previous is not None and timestamp <= previous:
            return
        self._last_pose_ms = timestamp
        if self.started_at is None:
            if image is None and timestamp == self._last_frame_ms:
                image = self._latest_image
            if round(now * 1000) - timestamp > _STANDING_FRESH_MS:
                self._restart_standing(self._pose_gap_feedback(timestamp))
                return
            if previous is not None and timestamp - previous > MAX_FRAME_GAP_MS:
                self._restart_standing(self._pose_gap_feedback(timestamp))
            if self.phase == "waiting":
                if self._frame_run_since_ms is not None and timestamp >= self._frame_run_since_ms:
                    self._collect_standing(timestamp, body, poses, image, now)
                return
        offset = timestamp - self._start_ms
        if self.phase == "prep" and offset < 0:
            if body is None or image is None:
                self._restart_standing(_POSE_GAP)
                return
            if not self._in_standing_position(body):
                self._restart_standing(_WAITING)
                return
            if not self._scoring.has_foot_view(image, body):
                self._reset_preparation(_FOOT_VIEW)
                return
            if self._detected_facing is not None:
                direction = detect_facing(poses[0], self._standing.torso_scale)
                if direction is not None and direction != self._detected_facing:
                    self._restart_standing(_FACING_CHANGED)
                    return
        self._scoring.add_pose(offset, body)
        self._scoring.advance(offset, self._cutoff_ms - self._start_ms)

    def set_cutoff(self, cutoff: float) -> None:
        if self.phase == "running":
            timestamp = max(self._start_ms, round(cutoff * 1000))
            self._cutoff_ms = min(self._cutoff_ms, timestamp)

    def finish(self, reason: str, now: float) -> None:
        if self.phase == "finished":
            return
        if self.started_at is not None:
            if reason != "completed":
                self.set_cutoff(now)
            if not self._saw_scoring_frame:
                self.review("未收到计分时段的摄像头画面")
            self._result = self._scoring.counter.finish(self._cutoff_ms - self._start_ms)
        self._scoring = self._latest_image = None
        self._samples.clear()
        self.reason = reason
        self.phase = "finished"
