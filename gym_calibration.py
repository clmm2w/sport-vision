"""Configure a fixed gym camera and verify that it stays in position."""

import json
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np


Zone = tuple[int, int, int, int]
MARKER_IDS = (0, 1)
WINDOW_NAME = "Gym station calibration"


def _dictionary():
    return cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)


def _detector():
    settings = cv2.aruco.DetectorParameters()
    settings.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(_dictionary(), settings)


def _marker_ids(values) -> tuple[int, int]:
    if (len(values) != 2 or any(type(value) is not int or not 0 <= value < 50 for value in values)
            or values[0] == values[1]):
        raise ValueError("Choose two different marker IDs between 0 and 49.")
    return tuple(values)


def _corners(detector, frame, marker_ids=MARKER_IDS) -> np.ndarray | None:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None:
        return None
    detected_ids = ids.ravel().tolist()
    if any(detected_ids.count(marker_id) != 1 for marker_id in marker_ids):
        return None
    return np.stack([corners[detected_ids.index(marker_id)].reshape(4, 2) for marker_id in marker_ids])


def _zone(values, width: int, height: int) -> Zone:
    if len(values) != 4 or any(type(value) is not int for value in values):
        raise ValueError("Expected four integer zone coordinates.")
    x1, y1, x2, y2 = values
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError("A calibration zone is outside the camera frame.")
    return x1, y1, x2, y2


def _validate_zones(hip: Zone, motion: Zone, corners: np.ndarray | None) -> None:
    if not (motion[0] <= hip[0] < hip[2] <= motion[2]
            and motion[1] <= hip[1] < hip[3] <= motion[3] and hip != motion):
        raise ValueError("The hip zone must be smaller than and inside the motion zone.")
    if corners is None:
        return
    for marker in corners:
        min_x, min_y = marker.min(axis=0)
        max_x, max_y = marker.max(axis=0)
        if (min_x < motion[2] and max_x > motion[0]
                and min_y < motion[3] and max_y > motion[1]):
            raise ValueError("Both markers must be outside the motion zone.")


@dataclass
class Calibration:
    camera_index: int
    frame_size: tuple[int, int]
    hip_zone: Zone
    motion_zone: Zone
    marker_corners: np.ndarray | None = field(repr=False)
    marker_ids: tuple[int, int] = MARKER_IDS
    _aruco: cv2.aruco.ArucoDetector | None = field(default=None, init=False, repr=False)

    @classmethod
    def fixed_view(cls, camera_index: int, frame) -> "Calibration":
        height, width = frame.shape[:2]
        motion = _zone((width * 4 // 100, height // 5, width * 96 // 100, height * 98 // 100), width, height)
        hip = _zone((width // 5, height * 35 // 100, width * 4 // 5, height * 9 // 10), width, height)
        _validate_zones(hip, motion, None)
        return cls(camera_index, (width, height), hip, motion, None)

    @classmethod
    def load(cls, config_path: Path) -> "Calibration":
        try:
            data = json.loads(config_path.read_text(encoding="utf-8"))
            camera_index = data["camera_index"]
            width, height = data["frame_size"]
            if type(camera_index) is not int or camera_index < 0:
                raise ValueError("Expected a non-negative camera index.")
            if type(width) is not int or type(height) is not int or min(width, height) <= 0:
                raise ValueError("Invalid camera frame size.")
            hip = _zone(data["hip_zone"], width, height)
            motion = _zone(data["motion_zone"], width, height)
            marker_ids = _marker_ids(data.get("marker_ids", MARKER_IDS))
            corners = data["marker_corners"]
            if corners is not None:
                corners = np.asarray(corners, dtype=float)
                if (corners.shape != (2, 4, 2) or not np.isfinite(corners).all()
                        or not ((corners >= 0) & (corners < (width, height))).all()):
                    raise ValueError("Invalid marker corners.")
            _validate_zones(hip, motion, corners)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Invalid station calibration {config_path}: {error}") from error
        return cls(camera_index, (width, height), hip, motion, corners, marker_ids)

    def check(self, frame) -> str | None:
        """Return the reason the current frame cannot verify the camera position."""
        if frame.shape[1::-1] != self.frame_size:
            return "Camera resolution changed - recalibrate"
        if self.marker_corners is None:
            return None
        if self._aruco is None:
            self._aruco = _detector()
        corners = _corners(self._aruco, frame, self.marker_ids)
        if corners is None:
            return "Reference markers missing or duplicated"
        tolerance = max(5.0, 0.015 * min(self.frame_size))
        if np.linalg.norm(corners - self.marker_corners, axis=2).max() > tolerance:
            return "Camera or markers moved - recalibrate"
        return None

    def draw(self, frame) -> None:
        _draw_zone(frame, self.motion_zone, "Motion zone", (230, 185, 65))
        _draw_zone(frame, self.hip_zone, "Hip zone", (70, 205, 240))

    def save(self, config_path: Path) -> None:
        data = {
            "camera_index": self.camera_index,
            "frame_size": self.frame_size,
            "hip_zone": self.hip_zone,
            "motion_zone": self.motion_zone,
            "marker_corners": None if self.marker_corners is None else self.marker_corners.tolist(),
            "marker_ids": self.marker_ids,
        }
        config_path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=config_path.parent,
                                delete=False) as temporary:
            temp_path = Path(temporary.name)
            try:
                json.dump(data, temporary, indent=2)
                temporary.write("\n")
                temporary.close()
                temp_path.replace(config_path)
            finally:
                temp_path.unlink(missing_ok=True)


def _draw_zone(frame, zone: Zone, label: str, color: tuple[int, int, int]) -> None:
    x1, y1, x2, y2 = zone
    cv2.rectangle(frame, (x1, y1), (x2 - 1, y2 - 1), color, 2)
    cv2.putText(frame, label, (x1 + 3, max(18, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)


def _select_zone(frame, label: str) -> Zone:
    preview = frame.copy()
    cv2.putText(preview, f"Select {label}; Enter to confirm, C to cancel",
                (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (40, 240, 255), 2, cv2.LINE_AA)
    x, y, width, height = cv2.selectROI(WINDOW_NAME, preview, showCrosshair=False, fromCenter=False)
    if not width or not height:
        raise ValueError("Calibration cancelled. No settings were saved.")
    return x, y, x + width, y + height


def calibrate(camera_index: int, config_path: Path, marker_ids=MARKER_IDS) -> None:
    """Capture marker positions and select the two test zones from a camera preview."""
    marker_ids = _marker_ids(marker_ids)
    capture = cv2.VideoCapture(camera_index)
    window_open = False
    detector = _detector()
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot open camera {camera_index}. Check the device and permissions.")
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        window_open = True
        while True:
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"Cannot read from camera {camera_index}.")
            corners = _corners(detector, frame, marker_ids)
            preview = frame.copy()
            if corners is not None:
                cv2.aruco.drawDetectedMarkers(preview, list(corners.reshape(2, 1, 4, 2)),
                                             np.array(marker_ids, dtype=np.int32).reshape(-1, 1))
            message = ("Both markers found. Press Enter."
                       if corners is not None else f"Show one copy each of markers {marker_ids[0]} and {marker_ids[1]}.")
            cv2.putText(preview, message, (12, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (40, 240, 255), 2, cv2.LINE_AA)
            cv2.imshow(WINDOW_NAME, preview)
            key = cv2.waitKey(20) & 0xFF
            if key in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                raise ValueError("Calibration cancelled. No settings were saved.")
            if key in (10, 13) and corners is not None:
                break

        motion = _select_zone(frame, "motion zone")
        _draw_zone(frame, motion, "Motion zone", (230, 185, 65))
        hip = _select_zone(frame, "hip zone inside the motion zone")
        _validate_zones(hip, motion, corners)
        calibration = Calibration(camera_index, frame.shape[1::-1], hip, motion, corners, marker_ids)
        calibration.save(config_path)
        print(f"Calibration saved to {config_path}", flush=True)
    finally:
        capture.release()
        if window_open:
            cv2.destroyAllWindows()


def write_markers(path: Path, marker_ids=MARKER_IDS) -> None:
    """Generate a printable black-and-white PNG with two labeled marker cutouts."""
    marker_ids = _marker_ids(marker_ids)
    if path.suffix.lower() != ".png":
        raise ValueError("Marker output must be a .png file.")
    sheet = np.full((1700, 1200), 255, dtype=np.uint8)
    dictionary = _dictionary()
    for marker_id, top in zip(marker_ids, (140, 950)):
        sheet[top:top + 500, 350:850] = cv2.aruco.generateImageMarker(dictionary, marker_id, 500)
        cv2.putText(sheet, f"Marker {marker_id}", (465, top + 580),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.8, 0, 3, cv2.LINE_AA)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), sheet):
        raise OSError(f"Could not write markers to {path}")
