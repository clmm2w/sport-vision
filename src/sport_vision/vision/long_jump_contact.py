"""在固定机位的落地帧中查找有前景证据的鞋底后缘。"""

from math import ceil, floor, hypot, isfinite

import cv2
import numpy as np

Point = tuple[float, float]


def find_shoe_contact(
    frame: np.ndarray, background: np.ndarray, heel: Point, toe: Point
) -> Point | None:
    """返回图像中的可见鞋底候选点，是否触地由调用方结合录像判断。"""
    if (
        frame.shape != background.shape
        or frame.ndim != 3
        or frame.shape[2] != 3
        or frame.dtype != np.uint8
        or background.dtype != np.uint8
        or not all(isfinite(value) for value in (*heel, *toe))
    ):
        return None

    height, width = frame.shape[:2]
    hx, hy = heel
    tx, ty = toe
    foot_length = hypot(hx - tx, hy - ty)
    if abs(hx - tx) < max(8, 0.6 * foot_length):
        return None
    if not all(0 <= x < width and 0 <= y < height for x, y in (heel, toe)):
        return None

    rear_direction = 1 if hx > tx else -1
    front_x = tx - rear_direction * 0.3 * foot_length
    rear_x = hx + rear_direction * 1.15 * foot_length
    x0 = max(0, floor(min(front_x, rear_x)))
    x1 = min(width, ceil(max(front_x, rear_x)) + 1)
    y0 = max(0, floor(min(hy, ty) - 0.4 * foot_length))
    y1 = min(height, ceil(max(hy, ty) + 0.55 * foot_length) + 1)
    patch = np.s_[y0:y1, x0:x1]

    # 印刷刻度随亮度变化的差分通常强于色度差分，先尝试用色度提取鞋底。
    lab_frame = cv2.cvtColor(frame[patch], cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_background = cv2.cvtColor(background[patch], cv2.COLOR_BGR2LAB).astype(np.float32)
    difference = cv2.GaussianBlur(lab_frame - lab_background, (5, 5), 1)
    chroma = np.linalg.norm(difference[:, :, 1:], axis=2)
    offset_heel = hx - x0, hy - y0
    offset_toe = tx - x0, ty - y0
    point = _lower_rear_edge(chroma >= 9, offset_heel, offset_toe, foot_length, rear_direction)
    if point is None and np.percentile(chroma, 90) < 9:
        point = _lower_rear_edge(
            np.abs(difference[:, :, 0]) >= 38,
            offset_heel,
            offset_toe,
            foot_length,
            rear_direction,
        )
    return (point[0] + x0, point[1] + y0) if point is not None else None


def _lower_rear_edge(
    foreground: np.ndarray, heel: Point, toe: Point, foot_length: float, rear_direction: int
) -> Point | None:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(foreground.astype(np.uint8), cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    radius = max(3.0, 0.22 * foot_length)
    candidates = []
    for label in range(1, count):
        x, _, width, _, area = stats[label]
        if width < 0.65 * abs(heel[0] - toe[0]) or area < 0.09 * foot_length**2:
            continue
        # 截断的后缘或与画面下方连通的前景无法给出可靠边界。
        rear_clipped = x + width == mask.shape[1] if rear_direction > 0 else x == 0
        if rear_clipped:
            continue
        rows, cols = np.nonzero(labels == label)
        if rows.max() >= mask.shape[0] - 2:
            continue
        if any(np.min((cols - px) ** 2 + (rows - py) ** 2) > radius**2 for px, py in (heel, toe)):
            continue

        lower_edge = np.full(mask.shape[1], -1)
        np.maximum.at(lower_edge, cols, rows)
        shoe_columns = np.flatnonzero(lower_edge >= 0)
        sole_level = float(np.percentile(lower_edge[shoe_columns], 80))
        sole_columns = shoe_columns[lower_edge[shoe_columns] >= sole_level - 0.11 * foot_length]
        if len(sole_columns) < 0.38 * abs(heel[0] - toe[0]):
            continue
        spans = np.split(sole_columns, np.flatnonzero(np.diff(sole_columns) > 1) + 1)
        for span in spans:
            if len(span) < 0.28 * abs(heel[0] - toe[0]):
                continue
            edge_x = int(span[-1] if rear_direction > 0 else span[0])
            if (edge_x - heel[0]) * rear_direction < -0.2 * foot_length:
                continue
            edge_y = int(lower_edge[edge_x])
            if edge_y < max(heel[1], toe[1]) - 0.1 * foot_length:
                continue
            candidates.append((float(edge_x), float(edge_y)))

    if len(candidates) != 1:
        return None
    return candidates[0]
