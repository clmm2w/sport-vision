"""立定跳远垫的平面标定和画面运动坐标。"""

from collections.abc import Sequence
from dataclasses import dataclass
from math import hypot, isfinite

import cv2
import numpy as np


Point = tuple[float, float]


@dataclass(frozen=True)
class MatScaleLine:
    distance_cm: float
    far: Point
    near: Point


class MatCalibration:
    """按起始远侧、起始近侧、结束近侧、结束远侧输入四个画面点。"""

    def __init__(self, points: Sequence[Point], reference_cm: float, *, start_cm: float = 0):
        try:
            start_cm, reference_cm = float(start_cm), float(reference_cm)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("请输入有效的标定刻度。") from error
        if not (isfinite(start_cm) and isfinite(reference_cm) and 0 <= start_cm < reference_cm):
            raise ValueError("标定刻度必须为非负数，且结束刻度必须大于起始刻度。")

        try:
            corners = np.asarray(points, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("请选择四个有效的垫面标定点。") from error
        if corners.shape != (4, 2) or not np.isfinite(corners).all():
            raise ValueError("请选择四个有效的垫面标定点。")

        self._center = corners.mean(axis=0)
        shifted = corners - self._center
        self._extent = float(np.abs(shifted).max())
        if not isfinite(self._extent) or self._extent <= 0:
            raise ValueError("标定点无法组成垫面区域。")
        normalized = shifted / self._extent
        edges = np.roll(normalized, -1, axis=0) - normalized
        following = np.roll(edges, -1, axis=0)
        turns = edges[:, 0] * following[:, 1] - edges[:, 1] * following[:, 0]
        if not (np.all(turns > 1e-6) or np.all(turns < -1e-6)):
            raise ValueError("标定点顺序错误或距离太近，请沿垫面边缘依次取四个点。")

        unit_mat = np.array([(0, 0), (0, 1), (1, 1), (1, 0)], dtype=np.float32)
        self._projection = cv2.getPerspectiveTransform(normalized.astype(np.float32), unit_mat)
        if not np.isfinite(self._projection).all() or np.linalg.det(self._projection) == 0:
            raise ValueError("标定点无法组成垫面区域。")

        self.points = tuple((float(x), float(y)) for x, y in corners)
        self.reference_cm = reference_cm
        self.start_cm = start_cm
        self._length_cm = reference_cm - start_cm
        self._start_center = (corners[0] + corners[1]) * 0.5
        end_center = (corners[2] + corners[3]) * 0.5
        dx, dy = end_center - self._start_center
        length_px = hypot(dx, dy)
        self._forward = np.array([dx, dy]) / length_px
        self._up = np.array([dy, -dx]) / length_px
        if self._up[1] > 0:
            self._up *= -1
        self._scale = self._length_cm / length_px

    @staticmethod
    def _pixel(point: Point) -> np.ndarray:
        try:
            pixel = np.asarray(point, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("请选择有效的画面坐标。") from error
        if pixel.shape != (2,) or not np.isfinite(pixel).all():
            raise ValueError("请选择有效的画面坐标。")
        return pixel

    def project(self, point: Point) -> Point:
        """返回垫面纵向厘米坐标和远侧零、近侧一的横向比例。"""
        x, y = (self._pixel(point) - self._center) / self._extent
        longitudinal, lateral, scale = self._projection @ [x, y, 1]
        if not isfinite(scale) or scale <= 1e-6:
            raise ValueError("所选位置超出垫面可测量范围。")
        distance = self.start_cm + self._length_cm * float(longitudinal / scale)
        width_fraction = float(lateral / scale)
        if not (isfinite(distance) and isfinite(width_fraction)):
            raise ValueError("所选位置超出垫面可测量范围。")
        return distance, width_fraction

    def image_motion(self, point: Point) -> Point:
        """返回画面上的近似纵向位置和垂直位移，供动作识别使用。"""
        delta = self._pixel(point) - self._start_center
        forward = self.start_cm + float(delta @ self._forward) * self._scale
        height = float(delta @ self._up) * self._scale
        return forward, height


class SegmentedMatCalibration:
    """用相邻的实测刻度线划分垫面，每段独立换算距离。"""

    def __init__(self, lines: Sequence[MatScaleLine]):
        self.lines = tuple(lines)
        if len(self.lines) < 2:
            raise ValueError("请选择至少两条垫面刻度线。")

        first, last = self.lines[0], self.lines[-1]
        self.start_cm, self.reference_cm = first.distance_cm, last.distance_cm
        overall = self._between(first, last)
        self._segments = tuple(
            self._between(left, right) for left, right in zip(self.lines, self.lines[1:])
        )

        previous_far = previous_near = float("-inf")
        for line in self.lines:
            far, far_side = overall.project(line.far)
            near, near_side = overall.project(line.near)
            if far <= previous_far or near <= previous_near or far_side >= near_side:
                raise ValueError("刻度线在画面中的顺序不一致，请核对远端和近端。")
            previous_far, previous_near = far, near

        self._boundaries = []
        for line, following in zip(self.lines[1:-1], self.lines[2:]):
            far = np.asarray(line.far, dtype=float)
            dx, dy = np.asarray(line.near, dtype=float) - far
            normal = np.array([-dy, dx])
            if (np.asarray(following.far) - far) @ normal < 0:
                normal *= -1
            self._boundaries.append((far, normal))

    @staticmethod
    def _between(left: MatScaleLine, right: MatScaleLine) -> MatCalibration:
        return MatCalibration(
            (left.far, left.near, right.near, right.far),
            right.distance_cm,
            start_cm=left.distance_cm,
        )

    def project(self, point: Point) -> Point:
        pixel = MatCalibration._pixel(point)
        for (far, normal), segment in zip(self._boundaries, self._segments):
            if (pixel - far) @ normal < 0:
                return segment.project(point)
        return self._segments[-1].project(point)
