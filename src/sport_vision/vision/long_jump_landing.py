"""用连续录像帧核对近侧鞋底的下降和稳定。"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from math import isfinite

import cv2
import numpy as np

Point = tuple[float, float]

# 原始画面的鞋底轮廓存在几像素抖动，模板搜索从像素误差范围内找支撑证据。
HORIZONTAL_TOLERANCE = 6
VERTICAL_TOLERANCE = 5
MIN_APPROACH_SHIFT = 3
LEVEL_TOLERANCE = 2
MAX_FRAME_GAP = 0.055
APPROACH_WINDOW = 0.065
SUPPORT_WINDOW = 0.08
MIN_SUPPORT_TIME = 0.055


@dataclass(frozen=True, slots=True)
class LandingFrame:
    time: float
    image: np.ndarray = field(repr=False, compare=False)
    contact: Point | None


@dataclass(frozen=True, slots=True)
class LandingRefinement:
    time: float
    point: Point


def refine_landing(frames: Sequence[LandingFrame]) -> LandingRefinement | None:
    """找出近侧鞋底由下降转为稳定的原始帧，供逐帧复核。"""
    if not frames:
        return None
    shape = frames[0].image.shape
    for index, frame in enumerate(frames):
        if (
            not isfinite(frame.time)
            or frame.image.shape != shape
            or frame.image.dtype != np.uint8
            or frame.image.ndim != 3
            or shape[2] != 3
        ):
            return None
        if index and not 0 < frame.time - frames[index - 1].time <= MAX_FRAME_GAP:
            return None
        if frame.contact is not None:
            x, y = frame.contact
            if not (0 <= x < shape[1] and 0 <= y < shape[0]):
                return None

    for index, frame in enumerate(frames):
        if frame.contact is None:
            continue
        before = _before_support(frames[:index], frame)
        if before is None:
            continue
        x, y = frame.contact
        forward = 1 if x > before[0] else -1
        if _stable_support(frames[index + 1 :], frame, forward):
            return LandingRefinement(frame.time, (x, y))
    return None


def _before_support(frames: Sequence[LandingFrame], target: LandingFrame) -> Point | None:
    x, y = target.contact
    descending = None
    for frame in reversed(frames):
        if target.time - frame.time > APPROACH_WINDOW:
            break
        if frame.contact is None:
            continue
        px, py = frame.contact
        # 若更早的鞋底已在这个高度明显横移，稍后停下的帧仍需复核。
        if abs(y - py) <= LEVEL_TOLERANCE and abs(x - px) > HORIZONTAL_TOLERANCE:
            return None
        if (
            descending is None
            and y - py >= VERTICAL_TOLERANCE
            and abs(x - px) >= MIN_APPROACH_SHIFT
        ):
            descending = frame.contact
    return descending


def _stable_support(frames: Sequence[LandingFrame], target: LandingFrame, forward: int) -> bool:
    x, y = target.contact
    px, py = round(x), round(y)
    # 模板取在候选后缘向鞋内的一侧，避免把垫面刻度当作静止的鞋。
    x0, x1 = sorted((px - forward * 5, px + forward * 50))
    y0, y1 = py - 32, py + 5
    left, right = x0 - HORIZONTAL_TOLERANCE, x1 + HORIZONTAL_TOLERANCE
    top, bottom = y0 - VERTICAL_TOLERANCE, y1 + VERTICAL_TOLERANCE
    height, width = target.image.shape[:2]
    if left < 0 or top < 0 or right > width or bottom > height:
        return False

    patch = cv2.cvtColor(target.image[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    patch_height, patch_width = patch.shape
    if patch.std() < 12:
        return False

    points_confirmed, num_frames, duration = 0, 0, 0.0
    for frame in frames:
        elapsed = frame.time - target.time
        if elapsed > SUPPORT_WINDOW + 1e-9:
            break
        if frame.contact is not None:
            cx, cy = frame.contact
            if abs(cx - x) > HORIZONTAL_TOLERANCE or abs(cy - y) > VERTICAL_TOLERANCE:
                return False
            points_confirmed += 1
        search = cv2.cvtColor(frame.image[top:bottom, left:right], cv2.COLOR_BGR2GRAY)
        similarity = cv2.matchTemplate(search, patch, cv2.TM_CCOEFF_NORMED)
        _, match, _, (match_x, match_y) = cv2.minMaxLoc(similarity)
        if match < 0.75 or patch.std() < 12:
            if num_frames == 0 or frame.contact is None:
                return False
            # 初次相邻帧已核对过外观，后续可用仍清晰可见的鞋底轮廓恢复模板。
            match_x = round(cx - x) + HORIZONTAL_TOLERANCE
            match_y = round(cy - y) + VERTICAL_TOLERANCE
        # 相邻帧允许光照和鞋形渐变，搜索范围仍锁定在首次选点以约束漂移。
        patch = search[match_y : match_y + patch_height, match_x : match_x + patch_width]
        num_frames += 1
        duration = elapsed
    return points_confirmed > 0 and num_frames >= 2 and duration >= MIN_SUPPORT_TIME
