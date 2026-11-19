"""Conservative frontal pull-up observations using a teacher-marked fixed bar."""

from dataclasses import dataclass
import logging
from math import acos, ceil, degrees, floor, hypot, isfinite
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from sport_vision.common.paths import DEFAULT_MODEL
from sport_vision.exercises.pullup_session import Hold, Observation, PullUpConfig
from sport_vision.exercises.situp_counter import Landmark
from sport_vision.exercises.tracking import pose_intrudes
from sport_vision.vision.pose import create_detector, detect_poses
from sport_vision.vision.single_pose import DirectMLPose


FEET = ((27, 29, 31), (28, 30, 32))
TORSO = (11, 12, 23, 24)
# The start cue tolerates some 2D elbow error. Scoring uses the full-extension threshold.
READY_ARM_ANGLE = 150.0
POSE_CANDIDATES = 3
POSE_MAX_SIDE = 960
CAMERA_MOTION_MAX_SIDE = 1280


@dataclass(frozen=True)
class BarLine:
    x1: float
    y1: float
    x2: float
    y2: float

    def y(self, x):
        return self.y1 + (self.y2 - self.y1) * (x - self.x1) / (self.x2 - self.x1)

    def distance(self, point):
        slope = (self.y2 - self.y1) / (self.x2 - self.x1)
        return abs(point.y - self.y(point.x)) / hypot(1, slope)

    def validate(self, frame):
        """Return a left-to-right, near-horizontal line within the original image."""
        if not all(isfinite(value) for value in (self.x1, self.y1, self.x2, self.y2)):
            raise ValueError("横杠端点坐标必须为有限数值")
        height, width = frame.shape[:2]
        line = self if self.x1 <= self.x2 else BarLine(self.x2, self.y2, self.x1, self.y1)
        if not all(
            0 <= x < width and 0 <= y < height for x, y in ((line.x1, line.y1), (line.x2, line.y2))
        ):
            raise ValueError("横杠端点必须位于原始画面内")
        if line.x2 - line.x1 < 30:
            raise ValueError("横杠标线至少需要 30 像素长")
        if abs(line.y2 - line.y1) > (line.x2 - line.x1) * 0.18:
            raise ValueError("横杠需接近水平，请调整摄像头")
        return line


class ManualBar:
    def __init__(self):
        self.line = None
        self.frame_shape = None
        self.failed = False
        self.issue = ""
        self.region = None

    def invalidate(self, issue):
        self.failed = True
        self.issue = issue


def validate_test_region(region, frame, line=None):
    """Validate two opposite corners in the original frame's pixel coordinates."""
    try:
        x1, y1, x2, y2 = (float(value) for value in region)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("测试区需要四个有效坐标") from error
    if not all(isfinite(value) for value in (x1, y1, x2, y2)):
        raise ValueError("测试区需要四个有效坐标")
    left, right = sorted((x1, x2))
    top, bottom = sorted((y1, y2))
    height, width = frame.shape[:2]
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError("测试区必须位于原始画面内")
    if min(right - left, bottom - top) < 30:
        raise ValueError("测试区宽和高至少需要 30 像素")
    if line is not None:
        start, end = max(line.x1, left), min(line.x2, right)
        if end - start < 30 or not all(top < line.y(x) < bottom for x in (start, end)):
            raise ValueError("请框入测试用的横杠、考生全身和落地区域")
    return left, top, right, bottom


def visible(points, indices, minimum=0.6):
    return len(points) > max(indices) and all(
        points[i].visibility >= minimum
        and all(isfinite(v) for v in (points[i].x, points[i].y, points[i].visibility))
        for i in indices
    )


def angle(a, b, c):
    u, v = (a.x - b.x, a.y - b.y), (c.x - b.x, c.y - b.y)
    length = hypot(*u) * hypot(*v)
    return (
        0.0 if length < 1 else degrees(acos(max(-1, min(1, (u[0] * v[0] + u[1] * v[1]) / length))))
    )


def scale_of(p):
    return hypot(p[11].x - p[12].x, p[11].y - p[12].y)


def midpoint(first, second):
    return (first.x + second.x) / 2, (first.y + second.y) / 2


def palm_point(p, wrist, fingers, scale, minimum):
    points = [p[index] for index in fingers if visible(p, (index,), minimum)]
    if points:
        x = sum(point.x for point in points) / len(points)
        y = sum(point.y for point in points) / len(points)
        if hypot(x - wrist.x, y - wrist.y) <= scale * 0.5:
            return Landmark(x, y, 1.0)
    return wrist


def hand_near_bar(bar, wrist, palm, scale, margin, region):
    def near(point):
        return (
            bar.distance(point) <= margin
            and bar.x1 - scale * 0.15 <= point.x <= bar.x2 + scale * 0.15
            and (region is None or region[0] <= point.x <= region[2])
        )

    if near(palm):
        return True
    # The palm model points can sit below the upper edge when fingers wrap over it.
    dx, dy = palm.x - wrist.x, palm.y - wrist.y
    length = hypot(dx, dy)
    if length < 1 or dy >= 0 or palm.y < bar.y(palm.x):
        return False
    extension = min(0.6, scale * 0.15 / length)
    contact = Landmark(palm.x + dx * extension, palm.y + dy * extension, 1.0)
    return near(contact)


def foot_heights(pose, minimum):
    return tuple(
        tuple(pose[i].y if visible(pose, (i,), minimum) else None for i in foot) for foot in FEET
    )


def feet_observed(heights):
    return all(
        ankle is not None and (heel is not None or toe is not None) for ankle, heel, toe in heights
    )


def feet_lift(standing, current):
    # Compare the same points so losing a low toe or heel cannot look like a lift.
    lifts = []
    for reference, foot in zip(standing, current):
        comparable = [
            a - b if a is not None and b is not None else None for a, b in zip(reference, foot)
        ]
        ankle, heel, toe = comparable
        if ankle is None or (heel is None and toe is None):
            return None
        lifts.extend(delta for delta in comparable if delta is not None)
    return min(lifts)


class CameraMotion:
    """Compare background features against the locked view, excluding the athlete."""

    def __init__(self, *, max_side=CAMERA_MOTION_MAX_SIDE):
        self.max_side = max_side
        self.reference = None
        self._full_reference = None
        self._source_shape = None
        self._scale = np.ones(2, np.float32)
        self.points = None
        self.initialized = False

    def set_reference(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self._source_shape = gray.shape
        height, width = gray.shape
        self.reference = gray
        self._full_reference = None
        self._scale = np.ones(2, np.float32)
        if self.max_side and max(gray.shape) > self.max_side:
            scale = self.max_side / max(gray.shape)
            size = (max(1, round(width * scale)), max(1, round(height * scale)))
            self.reference = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
            self._full_reference = gray
            self._scale = np.array([size[0] / width, size[1] / height], dtype=np.float32)
        self.points = None
        self.initialized = False

    def _background_points(self, pose, scale):
        height, width = self.reference.shape
        scale_x, scale_y = self._scale
        mask = np.full(self.reference.shape, 255, np.uint8)
        seen = [point for point in pose if point.visibility >= 0.6]
        if seen:
            margin = scale * 0.5
            x1 = max(0, int((min(point.x for point in seen) - margin) * scale_x))
            x2 = min(width, int((max(point.x for point in seen) + margin) * scale_x))
            y1 = max(0, int((min(point.y for point in seen) - margin) * scale_y))
            y2 = min(height, int((max(point.y for point in seen) + margin) * scale_y))
            mask[y1:y2, x1:x2] = 0
        return cv2.goodFeaturesToTrack(
            self.reference, 150, 0.02, 12 * min(scale_x, scale_y), mask=mask
        )

    def moved(self, frame, pose, scale):
        if self.reference is None:
            self.set_reference(frame)
        if frame.shape[:2] != self._source_shape:
            return True
        if not self.initialized:
            self.points = self._background_points(pose, scale)
            if self._full_reference is not None and (self.points is None or len(self.points) < 12):
                self.reference = self._full_reference
                self._scale = np.ones(2, np.float32)
                self.points = self._background_points(pose, scale)
            self._full_reference = None
            self.initialized = True
        if self.points is None or len(self.points) < 12:
            return False
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if gray.shape != self.reference.shape:
            height, width = self.reference.shape
            gray = cv2.resize(gray, (width, height), interpolation=cv2.INTER_AREA)
        current, status, _ = cv2.calcOpticalFlowPyrLK(self.reference, gray, self.points, None)
        if current is None or status is None:
            return False
        good = status.ravel() == 1
        if sum(good) < 12:
            return False
        # 还原原图像素后拟合，沿用原来的 RANSAC、位移、旋转和缩放判定阈值。
        matrix, inliers = cv2.estimateAffinePartial2D(
            self.points[good] / self._scale, current[good] / self._scale, method=cv2.RANSAC
        )
        if matrix is None or inliers is None or sum(inliers.ravel()) < 12:
            return False
        zoom = hypot(matrix[0, 0], matrix[1, 0])
        return (
            hypot(matrix[0, 2], matrix[1, 2]) > scale * 0.12
            or abs(matrix[1, 0]) > 0.035
            or not 0.95 < zoom < 1.05
        )


class PullUpVision:
    def __init__(self, pose_model, face_model, config=None, *, prefer_gpu=None):
        self.config = config or PullUpConfig()
        pose_path = Path(pose_model)
        if prefer_gpu is None:
            prefer_gpu = pose_path.resolve() == DEFAULT_MODEL.resolve()
        self.backend = dict(provider="CPUExecutionProvider", device="CPU", fallback_reason="")
        self._gpu_pose = None
        self.pose_detector = None
        if prefer_gpu:
            try:
                self._gpu_pose = DirectMLPose(pose_path.parent)
                self.backend = self._gpu_pose.backend
            except Exception as error:
                self.backend["fallback_reason"] = (
                    f"引体向上显卡初始化不可用，已改用 CPU：{type(error).__name__}"
                )
                logging.getLogger("sport_vision.client").warning(
                    "%s", self.backend["fallback_reason"], exc_info=True
                )
        if self._gpu_pose is None:
            self.pose_detector = create_detector(pose_model, num_poses=POSE_CANDIDATES)
        try:
            modes = mp.tasks.vision.RunningMode
            self.face_detector = mp.tasks.vision.FaceLandmarker.create_from_options(
                mp.tasks.vision.FaceLandmarkerOptions(
                    base_options=mp.tasks.BaseOptions(model_asset_path=str(face_model)),
                    running_mode=modes.IMAGE if self._gpu_pose is not None else modes.VIDEO,
                    num_faces=2,
                    min_face_detection_confidence=0.6,
                    min_face_presence_confidence=0.6,
                    min_tracking_confidence=0.6,
                )
            )
        except Exception:
            self._close_pose()
            raise
        self.reset()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        try:
            self._close_pose()
        finally:
            self.face_detector.close()

    def _close_pose(self):
        self._gpu_pose = None
        if self.pose_detector is not None:
            self.pose_detector.close()
            self.pose_detector = None

    def reset(self):
        # Calibration belongs to the camera installation, not an individual athlete.
        gpu = getattr(self, "_gpu_pose", None)
        if gpu is not None:
            gpu.reset_tracking()
        if not hasattr(self, "bar"):
            self.bar = ManualBar()
            self.camera_motion = CameraMotion()
            self._target_sequence = 0
        self.landmarks = None
        self.chin = None
        self.region = None
        self.identity_lost = False
        self.support_hold = Hold()
        self.last_time = None
        self._clear_candidate()

    def _clear_candidate(self):
        self.anchor = None
        self._shoulder = None
        self.last_seen = None
        self.target_id = None
        self.support = None
        self._standing_sample = None
        self.support_hold.reset()

    def _observe_standing(self, heights, hip_y, scale, now):
        position = (heights[0][0], heights[1][0], hip_y)
        sample = self._standing_sample
        if self.support_hold.since is not None:
            standing_position, standing_scale = sample
            movement = max(
                abs(current - past) for current, past in zip(position, standing_position)
            )
            if movement >= standing_scale * self.config.lift_distance:
                self.support_hold.reset()
        if self.support_hold.since is None:
            self._standing_sample = (position, scale)
        if self.support_hold.check(True, now, 0.3):
            # A step toward or away from the camera changes the standing height in pixels.
            self.support = (heights, hip_y, scale)

    def _remember_candidate(self, pose, now):
        if self.target_id is None:
            self._target_sequence += 1
            self.target_id = self._target_sequence
        self.anchor = (*midpoint(pose[23], pose[24]), scale_of(pose))
        self._shoulder = midpoint(pose[11], pose[12])
        self.last_seen = now

    def set_bar(self, line: BarLine, frame, *, region=None):
        line = line.validate(frame)
        region = validate_test_region(region, frame, line) if region is not None else None
        self.bar = ManualBar()
        self.bar.line = line
        self.bar.frame_shape = frame.shape[:2]
        self.bar.region = region
        gpu = getattr(self, "_gpu_pose", None)
        self.camera_motion = CameraMotion(
            max_side=CAMERA_MOTION_MAX_SIDE if gpu is not None else None
        )
        self.camera_motion.set_reference(frame)
        self.reset()

    def _inference_image(self, frame):
        if self.bar.region is None:
            return frame, (0, 0)
        left, top, right, bottom = self.bar.region
        height, width = frame.shape[:2]
        pad_x, pad_y = (right - left) * 0.1, (bottom - top) * 0.1
        x, y = max(0, floor(left - pad_x)), max(0, floor(top - pad_y))
        return frame[y : min(height, ceil(bottom + pad_y)), x : min(width, ceil(right + pad_x))], (
            x,
            y,
        )

    def _poses(self, frame, timestamp_ms, offset):
        height, width = frame.shape[:2]
        gpu = getattr(self, "_gpu_pose", None)
        if gpu is None:
            poses = detect_poses(self.pose_detector, frame, timestamp_ms)
        else:
            if max(height, width) > POSE_MAX_SIDE:
                scale = POSE_MAX_SIDE / max(height, width)
                frame = cv2.resize(
                    frame,
                    (max(1, round(width * scale)), max(1, round(height * scale))),
                    interpolation=cv2.INTER_AREA,
                )
            poses = gpu.detect_candidates(frame, timestamp_ms, limit=POSE_CANDIDATES)
        left, top = offset
        scale_x, scale_y = width / frame.shape[1], height / frame.shape[0]
        if scale_x == scale_y == 1 and left == top == 0:
            return poses
        return [
            [
                Landmark(point.x * scale_x + left, point.y * scale_y + top, point.visibility)
                for point in pose
            ]
            for pose in poses
        ]

    def _face(self, frame, p, timestamp_ms, scale, offset=(0, 0)):
        nose_visible = visible(p, (0,))
        gpu = getattr(self, "_gpu_pose", None)
        if gpu is not None:
            if not nose_visible:
                return None
            # 保留原像素下巴精度，为鼻点匹配范围预留周边脸部空间。
            radius = scale * 1.5
            nose = p[0]
            height, width = frame.shape[:2]
            left, top = max(0, floor(nose.x - radius)), max(0, floor(nose.y - radius))
            right = min(width, ceil(nose.x + radius))
            bottom = min(height, ceil(nose.y + radius))
            if right <= left or bottom <= top:
                return None
            frame = frame[top:bottom, left:right]
            offset = (left, top)
        height, width = frame.shape[:2]
        left, top = offset
        image = mp.Image(
            image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        )
        result = (
            self.face_detector.detect(image)
            if gpu is not None
            else self.face_detector.detect_for_video(image, timestamp_ms)
        )
        matches = []
        for face in result.face_landmarks:
            nose = face[1]
            if (
                not nose_visible
                or hypot(nose.x * width + left - p[0].x, nose.y * height + top - p[0].y)
                > scale * 0.35
            ):
                continue
            if abs(face[234].x - face[454].x) * width < 25:
                continue
            chin = face[152]
            if 0 < chin.x < 1 and 0 < chin.y < 1:
                matches.append((chin.x * width + left, chin.y * height + top))
        return matches[0] if len(matches) == 1 else None

    def _eligible_in_region(self, pose):
        if not visible(pose, TORSO, self.config.visibility):
            return False
        left, top, right, bottom = self.bar.region
        shoulder_x, shoulder_y = midpoint(pose[11], pose[12])
        hip_x, hip_y = midpoint(pose[23], pose[24])
        return (
            left <= (shoulder_x + hip_x) / 2 <= right and top <= (shoulder_y + hip_y) / 2 <= bottom
        )

    def _matches_candidate(self, pose):
        x, y, scale = self.anchor
        hip_x, hip_y = midpoint(pose[23], pose[24])
        shoulder_x, shoulder_y = midpoint(pose[11], pose[12])
        old_shoulder_x, old_shoulder_y = self._shoulder
        return (
            hypot(hip_x - x, hip_y - y) <= scale * 1.5
            and hypot(shoulder_x - old_shoulder_x, shoulder_y - old_shoulder_y) <= scale * 1.5
            and 0.65 < scale_of(pose) / scale < 1.5
        )

    def _overlaps_candidate(self, intruders, candidate):
        torso = [candidate[i] for i in TORSO]
        margin = scale_of(candidate) * 0.1
        bounds = (
            min(point.x for point in torso) - margin,
            min(point.y for point in torso) - margin,
            max(point.x for point in torso) + margin,
            max(point.y for point in torso) + margin,
        )
        return any(
            pose_intrudes(pose, bounds, minimum=self.config.visibility)
            for pose in intruders
            if pose is not candidate
        )

    def _select_region_pose(self, poses, now, running):
        intruders = [
            pose
            for pose in poses
            if pose_intrudes(pose, self.bar.region, minimum=self.config.visibility)
        ]
        occupied = bool(intruders)
        if self.identity_lost:
            return None, Observation(occupied=occupied, fatal=True, issue="运动员身份不确定")
        eligible = [pose for pose in intruders if self._eligible_in_region(pose)]
        if self.anchor is not None:
            matches = (
                [pose for pose in eligible if self._matches_candidate(pose)]
                if now - self.last_seen <= self.config.max_gap
                else []
            )
            if len(matches) == 1 and not self._overlaps_candidate(intruders, matches[0]):
                candidate = matches[0]
                if len(intruders) == 1:
                    return candidate, None
                self._remember_candidate(candidate, now)
                self.support_hold.reset()
                return None, Observation(
                    occupied=True, issue="请让其他人离开测试区", target_id=self.target_id
                )
        if running:
            self.identity_lost = True
            return None, Observation(occupied=occupied, fatal=True, issue="运动员身份不确定")
        if self.anchor is not None:
            self._clear_candidate()
        if len(intruders) == 1 and eligible:
            return eligible[0], None
        return None, Observation(
            occupied=occupied,
            issue="请让其他人离开测试区" if len(intruders) > 1 else "请在测试区内全身入镜",
        )

    def _select_legacy_pose(self, poses, now, running):
        cfg = self.config
        # Include partial people touching the marked station in the ambiguity check.
        if self.region is not None:
            lo, hi = self.region
            poses = [
                p
                for p in poses
                if any(point.visibility >= cfg.visibility and lo <= point.x <= hi for point in p)
            ]
        occupied = bool(poses)
        lost = running and self.last_seen is not None and now - self.last_seen > cfg.identity_gap
        if len(poses) != 1 or not visible(poses[0], TORSO, cfg.visibility):
            self.support_hold.reset()
            if running and (lost or len(poses) > 1):
                self.identity_lost = True
            elif not running and self.region is None:
                self._clear_candidate()
            return None, Observation(
                occupied=occupied,
                fatal=self.identity_lost,
                issue="测试区内出现多人" if len(poses) > 1 else "运动员未完整出现在画面内",
            )
        p = poses[0]
        scale = scale_of(p)
        if scale >= cfg.min_shoulder_pixels and self.anchor is not None:
            hip = midpoint(p[23], p[24])
            x, y, old_scale = self.anchor
            if (
                hypot(hip[0] - x, hip[1] - y) > old_scale * 1.5
                or not 0.65 < scale / old_scale < 1.5
            ):
                if running or self.region is not None:
                    self.identity_lost = True
                else:
                    # Before gripping the marked bar, walking into position starts a fresh baseline.
                    self._clear_candidate()
        if lost:
            self.identity_lost = True
        if self.identity_lost:
            return None, Observation(
                present=True, occupied=occupied, fatal=True, issue="运动员身份不确定"
            )
        return p, None

    def observe(self, frame, timestamp_ms, now, *, running=False):
        cfg = self.config
        self.chin = None
        self.landmarks = None
        gap = self.last_time is not None and now - self.last_time > cfg.max_gap
        self.last_time = now
        if gap:
            self.support_hold.reset()
        if self.bar.line is not None and frame.shape[:2] != self.bar.frame_shape:
            self.bar.invalidate("画面尺寸已改变，请重新标记横杠和确认测试区")
        if self.bar.failed:
            return Observation(fatal=True, issue=self.bar.issue or "横杠校准失效，请重新标记")
        inference_frame, offset = self._inference_image(frame)
        poses = self._poses(inference_frame, timestamp_ms, offset)
        if self.bar.region is not None:
            p, rejected = self._select_region_pose(poses, now, running)
        else:
            p, rejected = self._select_legacy_pose(poses, now, running)
        if rejected is not None:
            return rejected
        scale = scale_of(p)
        if scale < cfg.min_shoulder_pixels:
            self.support_hold.reset()
            return Observation(
                present=True,
                occupied=True,
                issue="人体在画面中过小，请将摄像头移近",
            )
        hip = midpoint(p[23], p[24])
        self._remember_candidate(p, now)
        self.landmarks = p
        bar = self.bar.line
        if bar is not None:
            if self.camera_motion.moved(frame, p, scale):
                self.bar.invalidate("摄像头发生移动，请重新标记横杠和确认测试区")
                return Observation(present=True, occupied=True, fatal=True, issue=self.bar.issue)
        # Pose eyes/nose approximate head top for the gesture only, never chin clearance.
        head = min(
            (p[i].y for i in (0, 1, 2, 3, 4, 5, 6) if visible(p, (i,), cfg.visibility)),
            default=None,
        )
        raised = head is not None and any(
            visible(p, (i,), cfg.visibility) and p[i].y < head - scale * 0.15 for i in (15, 16)
        )
        arms = visible(p, (11, 12, 13, 14, 15, 16), cfg.visibility)
        wrist_points = (p[15], p[16])
        hands = tuple(
            palm_point(p, wrist, fingers, scale, cfg.visibility)
            for wrist, fingers in zip(wrist_points, ((17, 19), (18, 20)))
        )
        region = self.bar.region
        grip = bool(
            bar
            and arms
            and all(
                hand_near_bar(bar, wrist, palm, scale, cfg.grip_distance * scale, region)
                for wrist, palm in zip(wrist_points, hands)
            )
        )
        if grip and self.bar.region is None and self.region is None:
            center = (p[11].x + p[12].x) / 2
            self.region = (
                max(center - scale * 1.75, bar.x1 - scale * 0.25),
                min(center + scale * 1.75, bar.x2 + scale * 0.25),
            )
        heights = foot_heights(p, cfg.visibility)
        feet_visible = feet_observed(heights)
        if (
            not running
            and not grip
            and feet_visible
            and visible(p, (25, 26), cfg.visibility)
            and all(
                angle(p[h], p[k], p[a]) >= cfg.straight_angle
                for h, k, a in ((23, 25, 27), (24, 26, 28))
            )
        ):
            self._observe_standing(heights, hip[1], scale, now)
        else:
            self.support_hold.reset()
        lifted = feet_clear = False
        lift = None
        if feet_visible and self.support is not None:
            standing_feet, old_hip, old_scale = self.support
            lift = feet_lift(standing_feet, heights)
            if lift is not None:
                feet_clear = lift > old_scale * cfg.clearance_margin
                lifted = lift > old_scale * cfg.lift_distance and (
                    old_hip - hip[1] > old_scale * cfg.lift_distance
                )
            else:
                feet_visible = False
        if bar is None:
            return Observation(present=True, occupied=True, issue="测试前请老师标记横杠")
        # A hanging athlete's hands are also overhead. Accept the gesture only
        # while the athlete's feet are still near their measured standing height.
        raised = raised and lift is not None and not feet_clear
        wrists = visible(p, (15, 16), cfg.visibility)
        released = (
            wrists
            and not grip
            and all(
                bar.distance(point) > scale * cfg.release_distance
                for point in (*hands, *wrist_points)
            )
        )
        if not arms:
            return Observation(
                present=True,
                raised=raised,
                released=released,
                occupied=True,
                unobservable=True,
                issue="双臂被遮挡",
                target_id=self.target_id,
            )
        arm_angle = min(angle(p[s], p[e], p[w]) for s, e, w in ((11, 13, 15), (12, 14, 16)))
        below = all(p[i].y > bar.y(p[i].x) for i in (11, 12, 23, 24))
        bottom = grip and below and arm_angle >= cfg.straight_angle
        if grip:
            if getattr(self, "_gpu_pose", None) is not None:
                self.chin = self._face(frame, p, timestamp_ms, scale)
            else:
                self.chin = self._face(inference_frame, p, timestamp_ms, scale, offset)
        face_ok = self.chin is not None
        possible_swing = (
            grip
            and feet_visible
            and abs((p[27].x + p[28].x) / 2 - hip[0]) > scale * cfg.swing_distance
        )
        hanging = grip and below and lifted and not possible_swing and arm_angle >= READY_ARM_ANGLE
        valid = face_ok and grip and feet_clear and not possible_swing
        top = valid and self.chin[1] < bar.y(self.chin[0]) - scale * cfg.chin_margin
        issue = ""
        if grip and not feet_visible:
            issue = "脚部被遮挡，无法确认离地"
        elif not running and not feet_visible:
            issue = "请让双脚完整入镜"
        elif not running and grip and not lifted:
            issue = (
                "请先在横杠下站稳，双脚完整入镜"
                if self.support is None
                else "请双脚离地，保持直臂悬垂"
            )
        elif grip and not feet_clear:
            issue = "脚部接近站立高度，请老师复核"
        elif possible_swing:
            issue = "可能存在摆动，请老师复核"
        elif not running and grip and not hanging:
            issue = "请伸直双臂，保持身体稳定"
        elif running and grip and not face_ok:
            issue = "面部被遮挡，无法确认下巴过杠"
        return Observation(
            present=True,
            valid=valid,
            raised=raised,
            hanging=hanging,
            bottom=bottom,
            top=top,
            released=released,
            issue=issue,
            occupied=True,
            unobservable=grip and (not feet_visible or not face_ok),
            target_id=self.target_id,
        )
