"""从侧身站姿和静止垂下的跳绳估计开测参数。"""

from collections.abc import Sequence
from math import isfinite

import cv2
import numpy as np

from sport_vision.exercises.situp_counter import Landmark
from sport_vision.vision.jump_rope import MIN_ROPE_SATURATION, MIN_ROPE_VALUE, Facing, Point


_FOOT_POINTS = ((29, 31), (30, 32))
_HUE_PERIOD = 180
_COLOR_BAND = 8


def detect_facing(pose: Sequence[Landmark], torso_scale: float) -> Facing | None:
    """双鞋的鞋跟到脚尖必须指向同一侧，且水平投影足够明显。"""
    if len(pose) < 33 or not isfinite(torso_scale) or torso_scale <= 0:
        return None
    shifts = []
    for heel_index, toe_index in _FOOT_POINTS:
        heel, toe = pose[heel_index], pose[toe_index]
        if any(
            not all(isfinite(value) for value in (point.x, point.y, point.visibility))
            or point.visibility < 0.5
            for point in (heel, toe)
        ):
            return None
        shifts.append(toe.x - heel.x)
    minimum_shift = max(3, 0.06 * torso_scale)
    if min(shifts) >= minimum_shift:
        return "right"
    if max(shifts) <= -minimum_shift:
        return "left"
    return None


def detect_rope_hue(
    image: np.ndarray, *, feet: Point, floor_y: float, scale_px: float
) -> int | None:
    """估计脚前细长垂绳的 OpenCV 色相，无法区分多个绳色时继续等待。"""
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        return None
    x, y = feet
    height, width = image.shape[:2]
    if not all(isfinite(value) for value in (x, y, floor_y, scale_px)) or scale_px < 30:
        return None
    if not 0 <= y < height or not 0 <= floor_y < height or abs(floor_y - y) > 0.10 * scale_px:
        return None
    left = max(0, round(x - 0.85 * scale_px))
    right = min(width, round(x + 0.85 * scale_px) + 1)
    top = max(0, round(floor_y - 0.80 * scale_px))
    bottom = min(height, round(floor_y + 0.06 * scale_px) + 1)
    if not 0 <= x < width or right <= left or bottom <= top:
        return None

    hsv = cv2.cvtColor(image[top:bottom, left:right], cv2.COLOR_BGR2HSV)
    hues = hsv[:, :, 0]
    saturation = hsv[:, :, 1] >= MIN_ROPE_SATURATION
    bright = hsv[:, :, 2] >= MIN_ROPE_VALUE
    visible = saturation & bright
    near_floor = max(0, round(floor_y - 0.20 * scale_px) - top)
    bottom_hues = hues[near_floor:][visible[near_floor:]]
    histogram = np.bincount(bottom_hues, minlength=_HUE_PERIOD)
    support = sum(np.roll(histogram, offset) for offset in range(-_COLOR_BAND, _COLOR_BAND + 1))
    centers = np.arange(_HUE_PERIOD)
    result = None
    while support.max() >= 8:
        center = int(np.argmax(support))
        relative = _relative_hue(centers, center)
        support[np.abs(relative) <= 2 * _COLOR_BAND] = 0
        mask = (visible & (np.abs(relative)[hues] <= _COLOR_BAND)).astype(np.uint8)
        candidate = _hanging_rope_hue(mask, hues, relative, scale_px, near_floor, center)
        if candidate is None:
            continue
        if result is not None and abs(_relative_hue(candidate, result)) > _COLOR_BAND:
            return None
        if result is None:
            result = candidate
    return result


def _relative_hue(hue, center: int):
    half_period = _HUE_PERIOD // 2
    return (hue - center + half_period) % _HUE_PERIOD - half_period


def _hanging_rope_hue(
    mask: np.ndarray,
    hues: np.ndarray,
    relative: np.ndarray,
    scale: float,
    near_floor: int,
    center: int,
) -> int | None:
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    _, top, widths, heights, _ = stats[1:].T
    # Filter small speckles together before inspecting whole components in Python.
    plausible = (widths >= 0.30 * scale) & (heights >= 0.15 * scale) & (top + heights > near_floor)
    candidates = []
    for label in np.flatnonzero(plausible) + 1:
        x, y, width, height, area = stats[label]
        box = np.s_[y : y + height, x : x + width]
        component = labels[box] == label
        thickness = cv2.distanceTransform(
            np.pad(component.astype(np.uint8), 1), cv2.DIST_L2, cv2.DIST_MASK_3
        )
        if thickness.max() > max(2.5, 0.025 * scale):
            continue
        rows, columns = np.nonzero(component)
        low = float(np.median(columns[rows >= height - 1 - 0.04 * scale]))
        raised = columns[rows <= height - 1 - 0.10 * scale]
        if raised.min() > low - 0.08 * scale or raised.max() < low + 0.08 * scale:
            continue
        hue = round(center + float(np.median(relative[hues[box][component]]))) % _HUE_PERIOD
        candidates.append((area, hue))
    return max(candidates)[1] if candidates else None
