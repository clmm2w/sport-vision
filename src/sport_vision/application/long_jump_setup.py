"""立定跳远机位标定的保存、读取和画面对齐检查。"""

from base64 import b64decode, b64encode
from binascii import Error as EncodingError
from dataclasses import dataclass
import json
from math import isfinite
from pathlib import Path

import cv2
import numpy as np

from sport_vision.common.local_artifacts import atomic_text_output
from sport_vision.vision.long_jump_alignment import MatPatch, capture_alignment, check_alignment
from sport_vision.vision.long_jump_calibration import (
    MatCalibration,
    MatScaleLine,
    SegmentedMatCalibration,
)


JumpMeasurement = MatCalibration | SegmentedMatCalibration


def _scale_lines(measurement: JumpMeasurement) -> tuple[MatScaleLine, ...]:
    if isinstance(measurement, SegmentedMatCalibration):
        return measurement.lines
    start_far, start_near, end_near, end_far = measurement.points
    return (
        MatScaleLine(measurement.start_cm, start_far, start_near),
        MatScaleLine(measurement.reference_cm, end_far, end_near),
    )


def encode_measurement(measurement: JumpMeasurement) -> list[dict]:
    return [
        {"cm": line.distance_cm, "far": line.far, "near": line.near}
        for line in _scale_lines(measurement)
    ]


def decode_measurement(data: list[dict]) -> SegmentedMatCalibration:
    return SegmentedMatCalibration(
        [MatScaleLine(float(item["cm"]), tuple(item["far"]), tuple(item["near"])) for item in data]
    )


@dataclass(frozen=True)
class JumpSetup:
    geometry: MatCalibration
    measurement: JumpMeasurement
    frame_size: tuple[int, int]
    patches: tuple[MatPatch, ...]
    reference_time: float = 0.0

    def __post_init__(self) -> None:
        width, height = self.frame_size
        if width <= 0 or height <= 0:
            raise ValueError("录像画面尺寸无效。")
        if not isfinite(self.reference_time) or self.reference_time < 0:
            raise ValueError("标定参考帧的时间无效。")
        if self.geometry.start_cm != 0 or not (
            0
            <= self.measurement.start_cm
            < self.measurement.reference_cm
            <= self.geometry.reference_cm
        ):
            raise ValueError("测距刻度超出整块垫面的标定范围。")
        if not self.patches:
            raise ValueError("空垫画面的刻度纹理太少，请换一帧再保存标定。")
        points = self.geometry.points + tuple(
            point for line in _scale_lines(self.measurement) for point in (line.far, line.near)
        )
        if not all(0 <= x < width and 0 <= y < height for x, y in points):
            raise ValueError("垫面标定点超出录像画面。")
        for patch in self.patches:
            rows, columns = patch.image.shape
            if not (
                0 <= patch.x < patch.x + columns <= width
                and 0 <= patch.y < patch.y + rows <= height
            ):
                raise ValueError("标定参考图超出录像画面。")

    @classmethod
    def from_frame(
        cls,
        background: np.ndarray,
        geometry: MatCalibration,
        measurement: JumpMeasurement,
        *,
        reference_time: float = 0.0,
    ) -> "JumpSetup":
        height, width = background.shape[:2]
        setup = cls(
            geometry,
            measurement,
            (width, height),
            capture_alignment(background, geometry),
            reference_time,
        )
        if setup.alignment(background) != "aligned":
            raise ValueError("空垫画面的刻度纹理太少，请换一帧再保存标定。")
        return setup

    def alignment(self, frame: np.ndarray) -> str:
        if frame.shape[:2] != self.frame_size[::-1]:
            return "size_changed"
        return check_alignment(frame, self.patches)


def save_jump_setup(path: Path, setup: JumpSetup) -> None:
    patches = []
    for patch in setup.patches:
        ok, image = cv2.imencode(".png", patch.image)
        if not ok:
            raise ValueError("无法生成标定参考图。")
        patches.append({"x": patch.x, "y": patch.y, "png": b64encode(image).decode("ascii")})
    data = {
        "version": 1,
        "size": setup.frame_size,
        "reference_time": setup.reference_time,
        "geometry": {"end_cm": setup.geometry.reference_cm, "points": setup.geometry.points},
        "scale": encode_measurement(setup.measurement),
        "patches": patches,
    }
    with atomic_text_output(path, encoding="utf-8") as stream:
        json.dump(data, stream, allow_nan=False, separators=(",", ":"))


def load_jump_setup(path: Path) -> JumpSetup:
    try:
        with path.open(encoding="utf-8") as stream:
            data = json.load(stream)
        if data["version"] != 1:
            raise ValueError("不支持此标定文件的版本。")
        size = tuple(data["size"])
        if len(size) != 2 or any(type(value) is not int for value in size):
            raise ValueError("标定文件的画面尺寸无效。")
        geometry = MatCalibration(data["geometry"]["points"], data["geometry"]["end_cm"])
        patches = []
        for item in data["patches"]:
            pixels = np.frombuffer(b64decode(item["png"], validate=True), dtype=np.uint8)
            image = cv2.imdecode(pixels, cv2.IMREAD_GRAYSCALE)
            x, y = item["x"], item["y"]
            if image is None or type(x) is not int or type(y) is not int:
                raise ValueError("标定参考图无效。")
            patches.append(MatPatch(x, y, image))
        return JumpSetup(
            geometry,
            decode_measurement(data["scale"]),
            size,
            tuple(patches),
            data.get("reference_time", 0.0),
        )
    except (KeyError, TypeError, ValueError, EncodingError, UnicodeError, cv2.error) as error:
        raise ValueError("标定文件内容无效，请重新建立标定。") from error
