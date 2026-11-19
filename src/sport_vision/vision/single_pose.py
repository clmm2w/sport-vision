"""每机位 BlazePose：DirectML 显卡推理，初始化失败回退 MediaPipe。

人体检测与坐标约定源自 OpenCV Zoo（Apache-2.0），Full 关键点模型由 ailia
发布，原始模型来自 MediaPipe；来源和许可证见
docs/gpu-inference.md。仅替换视觉边界，输出仍是原图坐标的 33 点 Landmark。
"""

import logging
from dataclasses import dataclass
from math import atan2, degrees, pi
from pathlib import Path

import cv2
import numpy as np

from sport_vision.exercises.situp_counter import Landmark
from sport_vision.exercises.tracking import (
    SupportPoints,
    duplicate_pose,
    overlaps_tracked_body,
    pose_head_distance,
    pose_repeats_leg_detection,
    support_distance,
    support_points,
)
from sport_vision.vision.gpu_device import preferred_adapter

DETECTOR_FILE = "person_detection_mediapipe_2023mar.onnx"
LANDMARK_FILE = "pose_landmark_full.onnx"
ROI_MARGIN = 1.25
SITUP_POSE_LIMIT = 4


@dataclass(frozen=True)
class _CandidateTrack:
    detection: tuple[np.ndarray, np.ndarray]
    roi: tuple[np.ndarray, np.ndarray]
    support: SupportPoints
    seen_at: int
    face_at: int | None


def anchors() -> np.ndarray:
    return np.array(
        [
            ((x + 0.5) / size, (y + 0.5) / size)
            for size, repeat in ((28, 2), (14, 2), (7, 6))
            for y in range(size)
            for x in range(size)
            for _ in range(repeat)
        ],
        dtype=np.float32,
    )


def sigmoid(values: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(values, -80, 80)))


def detection_input(frame: np.ndarray) -> tuple[np.ndarray, float, tuple[int, int]]:
    height, width = frame.shape[:2]
    scale = 224 / max(width, height)
    size = (max(1, int(width * scale)), max(1, int(height * scale)))
    resized = (
        cv2.cvtColor(cv2.resize(frame, size), cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1
    )
    left, top = (224 - size[0]) // 2, (224 - size[1]) // 2
    padded = np.zeros((224, 224, 3), dtype=np.float32)
    padded[top : top + size[1], left : left + size[0]] = resized
    return np.ascontiguousarray(padded.transpose(2, 0, 1)[None]), scale, (left, top)


def pose_transform(center: np.ndarray, top: np.ndarray, shape: tuple) -> np.ndarray | None:
    radius = float(np.linalg.norm(top - center))
    if (
        not np.isfinite(center).all()
        or not np.isfinite(radius)
        or not 6 <= radius <= max(shape[:2]) * 2
    ):
        return None
    radians = pi / 2 - atan2(-(top[1] - center[1]), top[0] - center[0])
    radians = (radians + pi) % (2 * pi) - pi
    # The auxiliary circle encloses the body before the training-time margin.
    # Omitting this expansion progressively crops hands/feet during tracking.
    transform = cv2.getRotationMatrix2D(
        tuple(map(float, center)), degrees(radians), 128 / (radius * ROI_MARGIN)
    )
    transform[:, 2] += np.array([128, 128]) - center
    return transform


def original_landmarks(raw: np.ndarray, transform: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    points = raw.reshape(39, 5)
    inverse = cv2.invertAffineTransform(transform)
    coordinates = np.c_[points[:, :2], np.ones(39)] @ inverse.T
    return coordinates, sigmoid(points[:, 3:5])


class DirectMLPose:
    """显卡人体检测和关键点推理，支持单人跟踪及多候选识别。"""

    def __init__(
        self, folder: Path, *, provider="DmlExecutionProvider", device: dict | None = None
    ) -> None:
        import onnxruntime as ort

        if provider not in ort.get_available_providers():
            raise RuntimeError("当前环境没有 DirectML 显卡后端。")
        device = preferred_adapter() if device is None else device
        options = ort.SessionOptions()
        options.enable_mem_pattern = False
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        options.log_severity_level = 3
        providers = (
            [(provider, {"device_id": str(device["id"])})]
            if provider == "DmlExecutionProvider"
            else [provider]
        )
        self.detector = ort.InferenceSession(
            str(folder / DETECTOR_FILE), options, providers=providers
        )
        self.landmarker = ort.InferenceSession(
            str(folder / LANDMARK_FILE), options, providers=providers
        )
        if (
            provider not in self.detector.get_providers()
            or provider not in self.landmarker.get_providers()
        ):
            raise RuntimeError("显卡后端未成功加载。")
        self.detector_input = self.detector.get_inputs()[0].name
        self.landmarker_input = self.landmarker.get_inputs()[0].name
        outputs = self.landmarker.get_outputs()
        self.landmark_output = next(node.name for node in outputs if node.shape == [1, 195])
        self.confidence_output = next(node.name for node in outputs if node.shape == [1, 1])
        self._anchors = anchors()
        self.reset_tracking()
        self.backend = dict(provider=provider, device=device["name"], fallback_reason="")
        # 首帧图优化在初始化预算内完成，不占用开测后的推理超时预算。
        self.detector.run(None, {self.detector_input: np.zeros((1, 3, 224, 224), np.float32)})
        self.landmarker.run(
            [self.landmark_output, self.confidence_output],
            {self.landmarker_input: np.zeros((1, 256, 256, 3), np.float32)},
        )

    def _detections(self, frame):
        tensor, scale, offset = detection_input(frame)
        outputs = self.detector.run(None, {self.detector_input: tensor})
        boxes = next(value[0] for value in outputs if value.shape[-1] == 12)
        scores = next(value.reshape(-1) for value in outputs if value.shape[-1] == 1)
        if len(scores) != len(self._anchors):
            raise RuntimeError("人体检测模型的锚点布局不兼容。")
        return boxes, scores, scale, offset

    def _detect(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        return self._highest_detection(*self._detections(frame))

    def _highest_detection(self, boxes, scores, scale, offset):
        index = int(np.argmax(scores))
        if float(sigmoid(scores[index])) < 0.5:
            return None
        points = (boxes[index, 4:].reshape(4, 2) / 224 + self._anchors[index]) * 224
        points = (points - offset) / scale
        return points[0], points[1]

    def reset_tracking(self) -> None:
        self._roi = self._last_timestamp = self._shape = None
        self._candidate_rois = []

    def _advance_tracking(self, shape, timestamp_ms, max_gap_ms):
        if self._last_timestamp is not None and (
            timestamp_ms <= self._last_timestamp
            or timestamp_ms - self._last_timestamp > max_gap_ms
            or shape != self._shape
        ):
            self.reset_tracking()
        self._last_timestamp, self._shape = timestamp_ms, shape

    @staticmethod
    def _matches_tracked_roi(center, top, tracked):
        previous_center, previous_top = tracked
        radius = np.linalg.norm(previous_top - previous_center)
        detected_radius = np.linalg.norm(top - center)
        return (
            np.linalg.norm(center - previous_center) < radius * 0.35
            and radius * 0.65 < detected_radius < radius * 1.5
        )

    def detect_candidates(
        self, frame: np.ndarray, timestamp_ms: int, *, limit: int, track_candidates: bool = False
    ) -> list[list[Landmark]]:
        """每帧重新检测，保留可由测试区规则判断的独立人体候选。"""
        boxes, scores, scale, offset = self._detections(frame)
        probabilities = sigmoid(scores)
        eligible = (probabilities > 0.5) & np.isfinite(boxes).all(axis=1)
        eligible &= (boxes[:, 2:4] > 0).all(axis=1)
        candidates = boxes[eligible]
        candidate_anchors = self._anchors[eligible] * 224
        sizes = candidates[:, 2:4]
        corners = candidates[:, :2] + candidate_anchors - sizes / 2
        # 在模型输入坐标计算交并比，去掉同一人的重复锚点。
        rectangles = np.column_stack((corners, sizes))
        indices = cv2.dnn.NMSBoxes(rectangles.tolist(), probabilities[eligible].tolist(), 0.5, 0.3)
        indices = np.asarray(indices, dtype=int).ravel()
        self._advance_tracking(frame.shape[:2], timestamp_ms, 750 if track_candidates else 250)
        points = candidates[indices, 4:8].reshape(-1, 2, 2) + candidate_anchors[indices, None]
        detections = (points - offset) / scale
        if track_candidates:
            faces = (candidates[indices, :2] + candidate_anchors[indices] - offset) / scale
            primary = self._primary_pose(
                frame,
                lambda: self._highest_detection(boxes, scores, scale, offset),
                verify_horizontal=True,
            )
            return self._track_candidates(frame, detections, limit, timestamp_ms, primary, faces)

        tracked = self._roi
        self._roi = None
        poses = []
        for center, top in detections[:limit]:
            landmarks = next_roi = None
            if (
                len(indices) == 1
                and tracked is not None
                and self._matches_tracked_roi(center, top, tracked)
            ):
                # 检测框逐帧有波动，已确认的唯一候选用关键点 ROI 保持连续。
                landmarks, next_roi = self._landmarks(frame, *tracked)
            if landmarks is None:
                landmarks, next_roi = self._landmarks(frame, center, top)
            if landmarks is not None:
                poses.append(landmarks)
                if len(indices) == 1:
                    self._roi = next_roi
        return poses

    def _track_candidates(self, frame, detections, limit, timestamp_ms, primary=None, faces=None):
        previous = [track for track in self._candidate_rois if timestamp_ms - track.seen_at <= 250]
        self._candidate_rois = []
        associations = [
            [
                index
                for index, track in enumerate(previous)
                if self._matches_tracked_roi(center, top, track.detection)
                or self._matches_tracked_roi(center, top, track.roi)
            ]
            for center, top in detections
        ]
        poses = [] if primary is None else [primary]
        regions = [] if primary is None else [self._roi]
        used = set()
        if primary is not None and self._roi is not None:
            matches = [
                i for i, roi in enumerate(detections) if self._matches_tracked_roi(*roi, self._roi)
            ]
            if len(matches) == 1:
                i = matches[0]
                if not associations[i] or (
                    faces is not None
                    and self._independent_face(primary, faces[i], detections[i], ())
                ):
                    used.add(i)
        verified = [] if primary is None else [bool(used)]
        interrupted = []
        for index, track in enumerate(previous):
            if len(poses) == limit:
                break
            matches = [i for i, indices in enumerate(associations) if index in indices]
            if not matches and any(
                self._near_roi(track.roi, detection) for detection in detections
            ):
                continue
            landmarks, next_roi = self._landmarks(frame, *track.roi)
            points = support_points(landmarks) if landmarks is not None else None
            matched = (
                len(matches) == 1
                and len(associations[matches[0]]) == 1
                and matches[0] not in used
                and next_roi is not None
                and self._belongs_to_detection(next_roi, detections, matches[0])
            )
            # 即使检测漏框或重复框，也先尝试连续取景。本帧必须有真实且连续的支撑点。
            continuous = (
                next_roi is not None
                and points is not None
                and all(any(old) and any(new) for old, new in zip(track.support[:2], points[:2]))
                and support_distance(
                    points, track.support, self._roi_radius(track.roi), (0.3, 0.4, 0.5)
                )
                is not None
            )
            if not (matched or continuous):
                if timestamp_ms - track.seen_at <= 160:
                    interrupted.append(track)
                continue
            face_at = track.face_at
            if (
                matched
                and faces is not None
                and self._independent_face(
                    landmarks, faces[matches[0]], detections[matches[0]], poses
                )
            ):
                face_at = timestamp_ms
            independent = face_at is not None and timestamp_ms - face_at <= 250
            if not independent and any(
                region is not None and self._near_roi(next_roi, region) for region in regions
            ):
                # 贴着已有骨架的副取景须曾定位到独立的头部，避免把重复框延续为另一人。
                continue
            if any(
                not (matched and independent and other_verified) and duplicate_pose(landmarks, pose)
                for pose, other_verified in zip(poses, verified)
            ):
                continue
            detection = track.detection
            if matched:
                used.add(matches[0])
                detection = tuple(detections[matches[0]])
            poses.append(landmarks)
            regions.append(next_roi)
            verified.append(matched and independent)
            self._candidate_rois.append(
                _CandidateTrack(detection, next_roi, points, timestamp_ms, face_at)
            )

        for index, detection in enumerate(detections[:limit]):
            if len(poses) == limit:
                break
            if index in used:
                continue
            landmarks, next_roi = self._acquire(frame, *detection, verify_horizontal=True)
            if landmarks is None:
                continue
            independent = faces is not None and self._independent_face(
                landmarks, faces[index], detection, poses
            )
            if any(
                duplicate_pose(landmarks, pose)
                or (
                    faces is not None
                    and not independent
                    and (
                        overlaps_tracked_body(landmarks, pose)
                        or pose_repeats_leg_detection(landmarks, pose, detection[0], faces[index])
                    )
                )
                for pose in poses
            ):
                continue
            if next_roi is not None:
                self._candidate_rois.append(
                    _CandidateTrack(
                        tuple(detection),
                        next_roi,
                        support_points(landmarks),
                        timestamp_ms,
                        timestamp_ms if independent else None,
                    )
                )
            poses.append(landmarks)
        for track in interrupted:
            if len(self._candidate_rois) == limit:
                break
            if not any(self._near_roi(track.roi, other.roi) for other in self._candidate_rois):
                self._candidate_rois.append(track)
        return poses

    @classmethod
    def _independent_face(cls, landmarks, face, roi, others):
        radius = cls._roi_radius(roi)
        distance = pose_head_distance(landmarks, face)
        if distance is None or distance > radius * 0.28:
            return False
        return all(
            other is None or other >= distance + radius * 0.08
            for other in (pose_head_distance(pose, face) for pose in others)
        )

    @staticmethod
    def _roi_radius(roi):
        return float(np.linalg.norm(roi[1] - roi[0]))

    @classmethod
    def _near_roi(cls, first, second):
        radius = max(cls._roi_radius(first), cls._roi_radius(second))
        return np.linalg.norm(first[0] - second[0]) <= radius * 0.55

    @classmethod
    def _belongs_to_detection(cls, roi, detections, index):
        detection = detections[index]
        if not cls._near_roi(roi, detection):
            return False
        distance = np.linalg.norm(roi[0] - detection[0])
        return all(
            i == index or np.linalg.norm(roi[0] - other[0]) >= distance
            for i, other in enumerate(detections)
        )

    def detect(self, frame: np.ndarray, timestamp_ms: int) -> list[list[Landmark]]:
        self._advance_tracking(frame.shape[:2], timestamp_ms, 750)
        landmarks = self._primary_pose(frame, lambda: self._detect(frame))
        return [landmarks] if landmarks is not None else []

    def _primary_pose(self, frame, acquire, *, verify_horizontal=False):
        if self._roi is not None:
            landmarks, self._roi = self._landmarks(frame, *self._roi)
        else:
            roi = acquire()
            if roi is None:
                return None
            landmarks, self._roi = self._acquire(frame, *roi, verify_horizontal=verify_horizontal)
        return landmarks

    def _acquire(self, frame, center, top, *, verify_horizontal=False):
        landmarks, next_roi = self._landmarks(frame, center, top)
        dx, dy = top - center
        if abs(dy) <= abs(dx) * 0.35:
            # 平躺时检测器可能把脚端当作头端。仅在原取景出现反常的腿部
            # 关系时试一次反向取景，并要求反向结果清楚识别屈膝。
            legs = self._leg_heights(landmarks) if landmarks else []
            should_reverse = (
                not any(min(leg) > 0.15 for leg in legs)
                if verify_horizontal
                else legs and all(max(leg) < -0.05 for leg in legs)
            )
            if should_reverse:
                alternate, alternate_roi = self._landmarks(frame, center, 2 * center - top)
                if (
                    alternate_roi is not None
                    and alternate
                    and any(min(leg) > 0.15 for leg in self._leg_heights(alternate))
                ):
                    return alternate, alternate_roi
        return landmarks, next_roi

    @staticmethod
    def _leg_heights(landmarks: list[Landmark]) -> list[tuple[float, float]]:
        heights = []
        for index in (0, 1):
            shoulder, hip, knee, ankle = (landmarks[i + index] for i in (11, 23, 25, 27))
            if min(p.visibility for p in (shoulder, hip, knee, ankle)) < 0.8:
                continue
            length = float(np.hypot(hip.x - shoulder.x, hip.y - shoulder.y))
            if length > 1:
                heights.append(((hip.y - knee.y) / length, (ankle.y - knee.y) / length))
        return heights

    def _landmarks(self, frame: np.ndarray, center: np.ndarray, top: np.ndarray):
        shape = frame.shape[:2]
        transform = pose_transform(center, top, shape)
        if transform is None:
            return None, None
        cropped = cv2.warpAffine(frame, transform, (256, 256), flags=cv2.INTER_LINEAR)
        tensor = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB).astype(np.float32)[None] / 255
        raw, confidence = self.landmarker.run(
            [self.landmark_output, self.confidence_output], {self.landmarker_input: tensor}
        )
        score = float(confidence.reshape(-1)[0])
        if not np.isfinite(raw).all() or not np.isfinite(score) or score < 0.5:
            return None, None
        coordinates, probabilities = original_landmarks(raw, transform)
        height, width = shape
        landmarks = [
            Landmark(
                float(x),
                float(y),
                float(visibility) if 0 <= x < width and 0 <= y < height else 0,
            )
            for (x, y), visibility in zip(coordinates[:33], probabilities[:33, 0])
        ]
        next_roi = (coordinates[33], coordinates[34])
        return landmarks, next_roi if pose_transform(*next_roi, shape) is not None else None


class SinglePoseDetector:
    def __init__(self, model: Path, *, num_poses: int = 1) -> None:
        self.model, self.detector = model, None
        self.num_poses = num_poses
        self.backend = dict(provider="CPUExecutionProvider", device="CPU", fallback_reason="")

    def __enter__(self):
        try:
            self.detector = DirectMLPose(self.model.parent)
            self.backend = self.detector.backend
        except Exception as error:
            from sport_vision.vision.pose import create_detector

            # 只在初始化选择后端；开测中的 GPU 错误仍交由控制器中断并保存，
            # 不在同一轮中混合两套模型的坐标。
            self.backend["fallback_reason"] = (
                f"显卡初始化不可用，已改用 CPU：{type(error).__name__}"
            )
            logging.getLogger("sport_vision.client").warning(
                "%s", self.backend["fallback_reason"], exc_info=True
            )
            self.detector = create_detector(self.model, num_poses=self.num_poses)
        return self

    def detect(self, frame: np.ndarray, timestamp_ms: int) -> list[list[Landmark]]:
        if isinstance(self.detector, DirectMLPose):
            if self.num_poses > 1:
                return self.detector.detect_candidates(
                    frame, timestamp_ms, limit=self.num_poses, track_candidates=True
                )
            return self.detector.detect(frame, timestamp_ms)
        from sport_vision.vision.pose import detect_poses

        return detect_poses(self.detector, frame, timestamp_ms)

    def __exit__(self, *args) -> None:
        if hasattr(self.detector, "close"):
            self.detector.close()
        self.detector = None
