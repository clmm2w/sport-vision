"""用候选鞋底附近的原始录像帧复核落地建议。"""

from math import ceil, floor, hypot

import numpy as np

from sport_vision.application.long_jump import is_near_mat_contact, landing_shoe_anchors
from sport_vision.exercises.long_jump import JumpAttempt
from sport_vision.media.playback import VideoPlayback
from sport_vision.vision.long_jump_calibration import MatCalibration, Point
from sport_vision.vision.long_jump_contact import find_shoe_contact
from sport_vision.vision.long_jump_landing import LandingFrame, LandingRefinement, refine_landing


LOOK_BEFORE = 0.16
LOOK_AFTER = 0.12
MAX_REFINEMENT_FRAMES = 64


def _shoe_region(heel: Point, toe: Point, length: float, width: int, height: int):
    return (
        max(0, floor(min(heel[0], toe[0]) - 1.4 * length)),
        max(0, floor(min(heel[1], toe[1]) - 0.65 * length)),
        min(width, ceil(max(heel[0], toe[0]) + 1.4 * length) + 1),
        min(height, ceil(max(heel[1], toe[1]) + 0.80 * length) + 1),
    )


def refine_landing_contact(
    player: VideoPlayback, attempt: JumpAttempt, background: np.ndarray, calibration: MatCalibration
) -> LandingRefinement | None:
    """从原始时间戳序列返回近侧触地候选，证据不连续时等待人工复核。"""
    anchors = landing_shoe_anchors(attempt, calibration)
    if anchors is None or attempt.landing is None or background.ndim != 3:
        return None
    coarse_time = attempt.landing.time

    source_heel, source_toe = anchors
    length = hypot(source_heel[0] - source_toe[0], source_heel[1] - source_toe[1])
    if length < 8:
        return None
    height, width = background.shape[:2]
    x0, y0, x1, y1 = _shoe_region(*anchors, length, width, height)
    if x0 >= x1 or y0 >= y1:
        return None

    heel = source_heel[0] - x0, source_heel[1] - y0
    toe = source_toe[0] - x0, source_toe[1] - y0
    empty = background[y0:y1, x0:x1]

    start = max(attempt.takeoff.time, coarse_time - LOOK_BEFORE)
    end = coarse_time + LOOK_AFTER
    frames = []
    coarse_contact_found = False
    sample = player.seek(start)
    while sample is not None and sample[0] <= end + 1e-6:
        time, frame = sample
        if time >= start - 1e-6 and (not frames or time > frames[-1].time):
            if len(frames) >= MAX_REFINEMENT_FRAMES or frame.shape != background.shape:
                return None
            # 保持局部坐标统一，只保留鞋部区域以限制录像窗口的内存用量。
            region = frame[y0:y1, x0:x1].copy()
            point = find_shoe_contact(region, empty, heel, toe)
            if point is not None and not is_near_mat_contact(
                (point[0] + x0, point[1] + y0), calibration
            ):
                point = None
            if time == coarse_time:
                coarse_contact_found = point is not None
            frames.append(LandingFrame(time, region, point))
        sample = player.next_frame()

    if not coarse_contact_found:
        return None
    refined = refine_landing(frames)
    if refined is None:
        return None
    return LandingRefinement(refined.time, (refined.point[0] + x0, refined.point[1] + y0))
