"""用跳远垫的印刷纹理检查标定位置。"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import cv2
import numpy as np

from sport_vision.vision.long_jump_calibration import MatCalibration


Alignment = Literal["aligned", "moved", "unverified"]


@dataclass(frozen=True, slots=True, eq=False)
class MatPatch:
    x: int
    y: int
    image: np.ndarray = field(repr=False)


def _gray(frame: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame


def _search_radius(frame: np.ndarray) -> int:
    return max(12, round(min(frame.shape[:2]) * 0.035))


def _match(frame: np.ndarray, patch: MatPatch, radius: int):
    height, width = patch.image.shape
    x = max(0, patch.x - radius)
    y = max(0, patch.y - radius)
    region = frame[y : patch.y + height + radius, x : patch.x + width + radius]
    if region.shape[0] < height or region.shape[1] < width:
        return None
    scores = cv2.matchTemplate(region, patch.image, cv2.TM_CCOEFF_NORMED)
    _, best, _, (peak_x, peak_y) = cv2.minMaxLoc(scores)
    if best < 0.75:
        return None
    # 同一个峰旁边的像素不视为另一个位置。周期刻度的第二个峰仍需排除。
    scores[
        max(0, peak_y - 3) : peak_y + 4,
        max(0, peak_x - 3) : peak_x + 4,
    ] = -1
    margin = best - float(scores.max())
    if margin < 0.06:
        return None
    return x + peak_x - patch.x, y + peak_y - patch.y, margin


def capture_alignment(frame: np.ndarray, geometry: MatCalibration) -> tuple[MatPatch, ...]:
    """在无遮挡的垫面上采集彼此分散、可区分的印刷刻度模板。"""
    frame = _gray(frame)
    height, width = frame.shape
    radius = _search_radius(frame)
    half_width = max(10, round(width * 0.009))
    half_height = max(7, round(height * 0.010))
    unit = np.array([(0, 0), (0, 1), (1, 1), (1, 0)], dtype=np.float32)
    projection = cv2.getPerspectiveTransform(unit, np.asarray(geometry.points, dtype=np.float32))
    patches = []
    # 避开用于四点标定的两端胶带，优先在有数字和长短刻度的两侧找纹理。
    for distance in np.linspace(0.22, 0.86, 7):
        for band in ((-0.06, 0.05, 0.16, 0.26), (0.75, 0.90, 1.05, 1.20, 1.32)):
            points = np.array([[(distance, lateral) for lateral in band]], dtype=np.float32)
            centers = cv2.perspectiveTransform(points, projection)[0]
            best_patch = None
            best_margin = 0.0
            for center_x, center_y in centers:
                x = round(float(center_x)) - half_width
                y = round(float(center_y)) - half_height
                x_end, y_end = x + 2 * half_width, y + 2 * half_height
                if not (0 <= x < x_end <= width and 0 <= y < y_end <= height):
                    continue
                tile = frame[y:y_end, x:x_end]
                if tile.std() < 7 or np.count_nonzero(tile > 225) > tile.size * 0.04:
                    continue
                candidate = MatPatch(x, y, tile)
                result = _match(frame, candidate, radius)
                if result is not None and result[2] > best_margin:
                    best_patch = candidate
                    best_margin = result[2]
            if best_patch is not None:
                patches.append(MatPatch(best_patch.x, best_patch.y, best_patch.image.copy()))
    return tuple(patches)


def _distributed(matches, patches: Sequence[MatPatch]) -> bool:
    if len(matches) < 3 or len({(p.x, p.y) for p in matches}) < 3:
        return False
    full_x = max(p.x for p in patches) - min(p.x for p in patches)
    full_y = max(p.y for p in patches) - min(p.y for p in patches)
    seen_x = max(p.x for p in matches) - min(p.x for p in matches)
    seen_y = max(p.y for p in matches) - min(p.y for p in matches)
    return seen_x >= full_x * 0.4 and seen_y >= full_y * 0.35


def check_alignment(frame: np.ndarray, patches: Sequence[MatPatch]) -> Alignment:
    """以分散区域的一致位移确认位置，遮挡或匹配歧义时返回待确认。"""
    if len(patches) < 3:
        return "unverified"
    frame = _gray(frame)
    radius = _search_radius(frame)
    tolerance = max(3, round(min(frame.shape) * 0.0025))
    matches = []
    for patch in patches:
        if not patch.image.size or patch.image.ndim != 2 or patch.image.std() < 7:
            continue
        result = _match(frame, patch, radius)
        if result is not None:
            matches.append((patch, result[0], result[1]))

    stationary = [patch for patch, dx, dy in matches if max(abs(dx), abs(dy)) <= tolerance]
    if len(matches) - len(stationary) <= 1 and _distributed(stationary, patches):
        return "aligned"

    shifted = [(patch, dx, dy) for patch, dx, dy in matches if max(abs(dx), abs(dy)) > tolerance]
    for _, dx, dy in shifted:
        coherent = [p for p, x, y in shifted if max(abs(x - dx), abs(y - dy)) <= 2]
        if len(matches) - len(coherent) <= 1 and _distributed(coherent, patches):
            return "moved"
    return "unverified"
