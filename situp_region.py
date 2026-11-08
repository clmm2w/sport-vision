"""Visible, adjustable single-camera sit-up test area."""

from dataclasses import dataclass

import cv2


Zone = tuple[int, int, int, int]
SELECT_WINDOW = "Select sit-up test area"
MIN_REGION_SIZE = 20


def _frame_size(frame) -> tuple[int, int]:
    shape = getattr(frame, "shape", ())
    if len(shape) < 2 or shape[0] <= 0 or shape[1] <= 0:
        raise ValueError("A non-empty camera frame is required to set the test area.")
    return shape[1], shape[0]


def _validate_zone(zone: Zone, size: tuple[int, int], minimum: int) -> None:
    if len(zone) != 4 or any(type(value) is not int for value in zone):
        raise ValueError("Test area coordinates must be four integers.")
    left, top, right, bottom = zone
    width, height = size
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError("The test area must stay inside the camera frame.")
    if right - left < minimum or bottom - top < minimum:
        raise ValueError(f"The test area must be at least {minimum} pixels wide and high.")


@dataclass(frozen=True)
class CameraRegion:
    frame_size: tuple[int, int]
    motion_zone: Zone
    hip_zone: Zone

    def __post_init__(self) -> None:
        if (len(self.frame_size) != 2
                or any(type(value) is not int or value <= 0 for value in self.frame_size)):
            raise ValueError("The camera frame size must contain two positive integers.")
        _validate_zone(self.motion_zone, self.frame_size, MIN_REGION_SIZE)
        _validate_zone(self.hip_zone, self.frame_size, 1)
        left, top, right, bottom = self.motion_zone
        hip_left, hip_top, hip_right, hip_bottom = self.hip_zone
        if not (left <= hip_left < hip_right <= right and top <= hip_top < hip_bottom <= bottom
                and self.hip_zone != self.motion_zone):
            raise ValueError("The hip area must be smaller than and inside the test area.")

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
        cv2.putText(preview, "Include the whole mat and sit-up motion; Enter: confirm | C: cancel",
                    (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 240, 255), 1, cv2.LINE_AA)
        opened = False
        try:
            cv2.namedWindow(SELECT_WINDOW, cv2.WINDOW_NORMAL)
            opened = True
            scale = min(1, 1100 / size[0], 720 / size[1])
            cv2.resizeWindow(SELECT_WINDOW, round(size[0] * scale), round(size[1] * scale))
            selected = cv2.selectROI(SELECT_WINDOW, preview, showCrosshair=False,
                                     fromCenter=False, printNotice=False)
            if len(selected) != 4 or any(type(value) is not int for value in selected):
                raise ValueError("The selected test area is invalid.")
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
            raise ValueError("Camera resolution changed. Adjust the test area again.")
        left, top, right, bottom = self.motion_zone
        color = (230, 185, 65)
        cv2.rectangle(frame, (left, top), (right - 1, bottom - 1), color, 2)
        cv2.putText(frame, "Test area | R: adjust", (left + 3, max(18, top - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
