"""确认侧视画面中可见的彩色绳体从鞋前经鞋底下方运动至鞋后。"""

from dataclasses import dataclass
from math import isfinite
from typing import Literal

import cv2
import numpy as np

Facing = Literal["left", "right"]
Point = tuple[float, float]
_Phase = Literal["front", "under", "behind"]

MAX_FRAME_GAP_MS = 55
MAX_PHASE_GAP_MS = 90
MIN_ROPE_SATURATION = 105
MIN_ROPE_VALUE = 75
_HUE_TOLERANCE = 12


@dataclass(frozen=True, slots=True)
class RopePassage:
    front_ms: int
    under_ms: int
    behind_ms: int


@dataclass(frozen=True, slots=True)
class _RopeObservation:
    phase: _Phase
    timestamp_ms: int
    x: float


class RopePassageDetector:
    """从按采集时间排列的原始 BGR 帧中确认单摇的过绳证据。

    需要固定机位下清晰可见的侧面或斜侧面、鞋底与地面的投影间隙，以及颜色区别于
    背景和服装的高饱和度绳。缺帧、遮挡和低对比度都可能使动作无法确认。
    """

    def __init__(
        self, *, floor_y: float, scale_px: float, facing: Facing, rope_hue: int = 60
    ) -> None:
        if not isfinite(floor_y) or floor_y < 0 or not isfinite(scale_px) or scale_px < 30:
            raise ValueError("需要可见的地面和至少 30 像素的躯干长度")
        if facing not in ("left", "right"):
            raise ValueError("朝向必须为 left 或 right")
        if not 0 <= rope_hue <= 179:
            raise ValueError("绳子色相必须在 0 到 179 之间")

        self._floor_y = floor_y
        self._scale = scale_px
        self._direction = 1 if facing == "right" else -1
        self._rope_hue = rope_hue
        self._last_ms: int | None = None
        self._shape: tuple[int, ...] | None = None
        self._front: _RopeObservation | None = None
        self._under: _RopeObservation | None = None

    def has_foot_view(self, frame: np.ndarray, feet: Point) -> bool:
        """检查鞋前、鞋后和脚下的检测区域是否完整入镜。"""
        return self._foot_crop(frame, feet) is not None

    def observe(
        self, frame: np.ndarray, timestamp_ms: int, feet: Point | None
    ) -> RopePassage | None:
        """feet 为双鞋中心横坐标和较低鞋底的纵坐标（源图像像素）。"""
        last_ms, self._last_ms = self._last_ms, timestamp_ms
        if last_ms is not None and timestamp_ms <= last_ms:
            self._discard()
            self._last_ms = last_ms
            return None
        if (last_ms is not None and timestamp_ms - last_ms > MAX_FRAME_GAP_MS) or (
            self._shape != frame.shape
        ):
            self._discard()
            self._shape = frame.shape

        if feet is None:
            self._discard()
            return None
        crop = self._foot_crop(frame, feet)
        if crop is None:
            self._discard()
            return None

        previous = self._under or self._front
        if previous is not None and timestamp_ms - previous.timestamp_ms > MAX_PHASE_GAP_MS:
            self._discard()

        observations = self._observe_lines(frame, crop, feet, timestamp_ms)
        if len(observations) > 1:
            self._discard()
        if len(observations) != 1:
            return None
        return self._advance(observations[0])

    def _discard(self) -> None:
        self._front = self._under = None

    def _advance(self, observation: _RopeObservation) -> RopePassage | None:
        if observation.phase == "front":
            self._front = observation
            self._under = None
            return None

        front, under = self._front, self._under
        minimum_shift = 0.12 * self._scale
        if observation.phase == "under":
            if front is not None and under is None:
                if self._direction * (front.x - observation.x) >= minimum_shift:
                    self._under = observation
            return None

        self._discard()
        if front is None or under is None:
            return None
        if self._direction * (under.x - observation.x) < minimum_shift:
            return None
        return RopePassage(front.timestamp_ms, under.timestamp_ms, observation.timestamp_ms)

    def _foot_crop(self, frame: np.ndarray, feet: Point) -> tuple[int, int, int, int] | None:
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
            return None
        height, width = frame.shape[:2]
        x, y = feet
        scale = self._scale
        if not isfinite(x) or not isfinite(y) or not 0 <= y < height:
            return None
        if not -0.10 * scale <= self._floor_y - y <= 0.65 * scale:
            return None
        left, right = round(x - 0.85 * scale), round(x + 0.85 * scale) + 1
        top = round(y - 0.46 * scale)
        bottom = round(self._floor_y + 0.06 * scale) + 1
        if not 0 <= left < right <= width or not 0 <= top < bottom <= height:
            return None
        return left, top, right, bottom

    def _observe_lines(
        self,
        frame: np.ndarray,
        crop: tuple[int, int, int, int],
        feet: Point,
        timestamp_ms: int,
    ) -> list[_RopeObservation]:
        left, top, right, bottom = crop
        hsv = cv2.cvtColor(frame[top:bottom, left:right], cv2.COLOR_BGR2HSV)
        mask = _hue_mask(hsv, self._rope_hue)
        if not np.any(mask):
            return []

        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        thickness = cv2.distanceTransform(mask, cv2.DIST_L2, cv2.DIST_MASK_3)
        observations = []
        for label in range(1, count):
            x, y, width, height, area = stats[label]
            if area < 8 or max(width, height) < 0.13 * self._scale:
                continue
            box = np.s_[y : y + height, x : x + width]
            component = labels[box] == label
            if thickness[box][component].max() > max(2.5, 0.025 * self._scale):
                continue
            line_y, line_x = np.nonzero(component)
            observation = self._classify(line_x + x + left, line_y + y + top, feet, timestamp_ms)
            if observation is not None:
                observations.append(observation)
            if len(observations) > 1:
                break
        return observations

    def _classify(
        self, line_x: np.ndarray, line_y: np.ndarray, feet: Point, timestamp_ms: int
    ) -> _RopeObservation | None:
        x, y = feet
        scale = self._scale
        tip_y = line_y.max()
        if not y - 0.21 * scale <= tip_y <= self._floor_y + 0.025 * scale:
            return None
        tip_x = float(np.median(line_x[line_y >= tip_y - max(2, 0.025 * scale)]))
        offset = self._direction * (tip_x - x)

        if abs(offset) >= 0.17 * scale and tip_y - line_y.min() >= 0.10 * scale:
            phase: _Phase = "front" if offset > 0 else "behind"
            return _RopeObservation(phase, timestamp_ms, tip_x)

        if abs(offset) > 0.10 * scale or self._floor_y - y < max(5, 0.05 * scale):
            return None
        # 鞋底下方的绳段需横跨双鞋中心，避免把单点亮斑或竖直线段当成过绳。
        center_width = 0.10 * scale
        under = line_x[
            (line_y >= y + max(2, 0.015 * scale))
            & (line_y <= self._floor_y + 0.025 * scale)
            & (np.abs(line_x - x) <= center_width)
        ]
        margin = max(2, 0.025 * scale)
        if under.size and under.min() <= x - margin and under.max() >= x + margin:
            return _RopeObservation("under", timestamp_ms, float(np.median(under)))
        return None


def _hue_mask(hsv: np.ndarray, hue: int) -> np.ndarray:
    low, high = hue - _HUE_TOLERANCE, hue + _HUE_TOLERANCE
    mask = cv2.inRange(
        hsv, (max(0, low), MIN_ROPE_SATURATION, MIN_ROPE_VALUE), (min(179, high), 255, 255)
    )
    if low < 0:
        mask |= cv2.inRange(hsv, (180 + low, MIN_ROPE_SATURATION, MIN_ROPE_VALUE), (179, 255, 255))
    if high > 179:
        mask |= cv2.inRange(hsv, (0, MIN_ROPE_SATURATION, MIN_ROPE_VALUE), (high - 180, 255, 255))
    return mask
