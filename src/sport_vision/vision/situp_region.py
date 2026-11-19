"""Visible, adjustable single-camera sit-up test area."""

from dataclasses import dataclass

import cv2
from sport_vision.common.ui_text import put_text


Zone = tuple[int, int, int, int]
SELECT_WINDOW = "选择仰卧起坐测试区"
MIN_REGION_SIZE = 20


def _frame_size(frame) -> tuple[int, int]:
    shape = getattr(frame, "shape", ())
    if len(shape) < 2 or shape[0] <= 0 or shape[1] <= 0:
        raise ValueError("设置测试区前需要有效的摄像头画面。")
    return shape[1], shape[0]


def _validate_zone(zone: Zone, size: tuple[int, int], minimum: int) -> None:
    if len(zone) != 4 or any(type(value) is not int for value in zone):
        raise ValueError("测试区坐标必须为四个整数。")
    left, top, right, bottom = zone
    width, height = size
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError("测试区必须位于摄像头画面内。")
    if right - left < minimum or bottom - top < minimum:
        raise ValueError(f"测试区的宽和高至少为 {minimum} 像素。")


@dataclass(frozen=True)
class CameraRegion:
    frame_size: tuple[int, int]
    motion_zone: Zone
    hip_zone: Zone

    def __post_init__(self) -> None:
        if len(self.frame_size) != 2 or any(
            type(value) is not int or value <= 0 for value in self.frame_size
        ):
            raise ValueError("摄像头画面尺寸必须为两个正整数。")
        _validate_zone(self.motion_zone, self.frame_size, MIN_REGION_SIZE)
        _validate_zone(self.hip_zone, self.frame_size, 1)
        left, top, right, bottom = self.motion_zone
        hip_left, hip_top, hip_right, hip_bottom = self.hip_zone
        if not (
            left <= hip_left < hip_right <= right
            and top <= hip_top < hip_bottom <= bottom
            and self.hip_zone != self.motion_zone
        ):
            raise ValueError("髋部区必须位于测试区内，且小于测试区。")

    @classmethod
    def default(cls, frame) -> "CameraRegion":
        width, height = _frame_size(frame)
        return cls(
            (width, height),
            (width * 4 // 100, height // 5, width * 96 // 100, height * 98 // 100),
            (width // 5, height * 35 // 100, width * 4 // 5, height * 9 // 10),
        )

    @classmethod
    def select(cls, frame) -> "CameraRegion | None":
        """Select the full movement with native Enter confirmation / C cancel."""
        size = _frame_size(frame)
        preview = frame.copy()
        put_text(
            preview,
            "请框住整张垫子和完整起坐动作；回车键：确认 | C：取消",
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (40, 240, 255),
            1,
            cv2.LINE_AA,
        )
        opened = False
        try:
            cv2.namedWindow(SELECT_WINDOW, cv2.WINDOW_NORMAL)
            opened = True
            scale = min(1, 1100 / size[0], 720 / size[1])
            cv2.resizeWindow(SELECT_WINDOW, round(size[0] * scale), round(size[1] * scale))
            selected = cv2.selectROI(
                SELECT_WINDOW, preview, showCrosshair=False, fromCenter=False, printNotice=False
            )
            if len(selected) != 4 or any(type(value) is not int for value in selected):
                raise ValueError("所选测试区无效。")
            x, y, width, height = selected
            if width == 0 or height == 0:
                return None
            motion = (x, y, x + width, y + height)
            _validate_zone(motion, size, MIN_REGION_SIZE)
            return cls(size, motion, (x + 1, y + 1, x + width - 1, y + height - 1))
        finally:
            if opened:
                cv2.destroyWindow(SELECT_WINDOW)

    def matches(self, frame) -> bool:
        try:
            return _frame_size(frame) == self.frame_size
        except ValueError:
            return False

    def draw(self, frame) -> None:
        if not self.matches(frame):
            raise ValueError("摄像头分辨率已改变，请重新调整测试区。")
        left, top, right, bottom = self.motion_zone
        color = (230, 185, 65)
        cv2.rectangle(frame, (left, top), (right - 1, bottom - 1), color, 2)
        put_text(
            frame,
            "测试区 | R：调整",
            (left + 3, max(18, top - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )
