"""从实拍录像提取立定跳远候选，使用人工确认的平面触地点测距。"""

from collections.abc import Callable, Iterator
from math import isfinite
from pathlib import Path

import cv2
import numpy as np

from sport_vision.common.paths import DEFAULT_MODEL
from sport_vision.exercises.long_jump import (
    MIN_LANDING_CONFIDENCE,
    JumpAttempt,
    JumpFoot,
    JumpObservation,
    detect_jumps,
)
from sport_vision.media.playback import VideoPlayback
from sport_vision.vision.long_jump_calibration import MatCalibration
from sport_vision.vision.long_jump_contact import find_shoe_contact
from sport_vision.vision.pose import create_detector, detect_poses


# 原始录像保留全部画面，姿态初筛每秒取约 13 帧。
SAMPLE_INTERVAL = 0.075
# 录像初筛的胶带参考线可能位于垫面内侧，临近边缘的鞋底仍可提供复核建议。
CONTACT_LATERAL_MARGIN = 0.25


def _inference_region(calibration: MatCalibration, width: int, height: int):
    xs, ys = zip(*calibration.points)
    return (
        max(0, round(min(xs) - width * 0.12)),
        max(0, round(min(ys) - height * 0.54)),
        min(width, round(max(xs) + width * 0.13)),
        min(height, round(max(ys) + height * 0.09)),
    )


def _visible_feet(poses, calibration: MatCalibration, offset, scale) -> Iterator[JumpFoot]:
    def source(point):
        return point.x / scale + offset[0], point.y / scale + offset[1]

    for pose_index, pose in enumerate(poses):
        hip = tuple((a + b) / 2 for a, b in zip(source(pose[23]), source(pose[24])))
        if not all(map(isfinite, hip)):
            continue
        hip_forward, hip_height = calibration.image_motion(hip)
        for heel_index, toe_index in ((29, 31), (30, 32)):
            heel, toe = pose[heel_index], pose[toe_index]
            confidence = min(heel.visibility, toe.visibility)
            point, heel_point = source(toe), source(heel)
            if not (confidence >= 0.55 and all(map(isfinite, (*point, *heel_point)))):
                continue
            forward, height = calibration.image_motion(point)
            heel_forward, heel_height = calibration.image_motion(heel_point)
            if not (
                0 < forward - heel_forward < 40
                and abs(height - heel_height) < 20
                and abs(forward - hip_forward) < 85
                and 32 < hip_height - height < 160
            ):
                continue
            try:
                distance, lateral = calibration.project(point)
            except ValueError:
                continue
            at_start = -25 <= distance <= 7 and -0.22 <= lateral <= 1.22
            yield JumpFoot(forward, height, confidence, at_start, heel_point, point, pose_index)


def suggest_landing_contact(
    attempt: JumpAttempt, frame: np.ndarray, background: np.ndarray, calibration: MatCalibration
) -> tuple[float, float] | None:
    """根据候选落地帧的近侧鞋底轮廓，提供人工可调整的建议点。"""
    anchors = landing_shoe_anchors(attempt, calibration)
    if anchors is None:
        return None
    point = find_shoe_contact(frame, background, *anchors)
    if point is not None and is_near_mat_contact(point, calibration):
        return point
    return None


def landing_shoe_anchors(
    attempt: JumpAttempt, calibration: MatCalibration
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    landing_foot = attempt.landing_foot
    if attempt.landing is None or landing_foot is None or landing_foot.pose_index is None:
        return None

    candidates = []
    for foot in attempt.landing.feet:
        if foot.heel is None or foot.toe is None:
            continue
        heel, toe = foot.heel, foot.toe
        midpoint = (heel[0] + toe[0]) / 2, (heel[1] + toe[1]) / 2
        try:
            forward, lateral = calibration.project(midpoint)
        except ValueError:
            continue
        if not (calibration.start_cm <= forward <= calibration.reference_cm):
            continue
        if not (-CONTACT_LATERAL_MARGIN <= lateral <= 1 + CONTACT_LATERAL_MARGIN):
            continue
        # 同一帧内场地还有其他姿态时，无法可靠区分鞋底归属。
        if foot.pose_index != landing_foot.pose_index:
            return None
        if foot.confidence >= MIN_LANDING_CONFIDENCE:
            candidates.append((lateral, heel, toe))

    candidates.sort(reverse=True)
    if not candidates:
        return None
    lateral, heel, toe = candidates[0]
    if lateral < 0.5 or (len(candidates) > 1 and lateral - candidates[1][0] < 0.1):
        return None
    return heel, toe


def is_near_mat_contact(point: tuple[float, float], calibration: MatCalibration) -> bool:
    try:
        forward, lateral = calibration.project(point)
    except ValueError:
        return False
    return (
        calibration.start_cm <= forward <= calibration.reference_cm
        and 0.5 <= lateral <= 1 + CONTACT_LATERAL_MARGIN
    )


def analyze_jumps(
    video: Path,
    calibration: MatCalibration,
    *,
    model: Path = DEFAULT_MODEL,
    progress: Callable[[float], None] | None = None,
) -> list[JumpAttempt]:
    """按原始录像时间戳初筛单人跳远，保留证据不全的候选供复核。"""
    if not model.is_file():
        raise ValueError(f"未找到人体姿态模型：{model}")

    def observations() -> Iterator[JumpObservation]:
        with VideoPlayback(video, cache_size=2) as playback:
            width = playback.metadata["width"]
            height = playback.metadata["height"]
            if not all(0 <= x < width and 0 <= y < height for x, y in calibration.points):
                raise ValueError("垫面标定点超出录像画面，请重新选点。")
            x1, y1, x2, y2 = _inference_region(calibration, width, height)
            scale = min(1.0, 1040 / (x2 - x1))
            size = round((x2 - x1) * scale), round((y2 - y1) * scale)
            duration = playback.metadata["duration"]
            last_sample = float("-inf")
            index = -1
            try:
                detector = create_detector(model, num_poses=4)
            except (OSError, RuntimeError, ValueError) as error:
                raise ValueError("无法加载人体姿态模型，请检查模型文件。") from error
            with detector:
                while (sample := playback.next_frame()) is not None:
                    index += 1
                    timestamp, frame = sample
                    if timestamp - last_sample < SAMPLE_INTERVAL:
                        continue
                    last_sample = timestamp
                    if progress is not None:
                        progress(min(1.0, timestamp / duration) if duration else 0.0)
                    cropped = cv2.resize(frame[y1:y2, x1:x2], size, interpolation=cv2.INTER_AREA)
                    poses = detect_poses(detector, cropped, round(timestamp * 1000))
                    feet = tuple(_visible_feet(poses, calibration, (x1, y1), scale))
                    yield JumpObservation(index, timestamp, feet)
            if index < 0:
                raise ValueError("录像中没有可解码的视频帧。")

    sequence = observations()
    try:
        return detect_jumps(sequence)
    finally:
        sequence.close()
