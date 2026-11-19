"""共享人体模型构建与原始坐标推理；不依赖界面入口。"""

from pathlib import Path
import cv2
import mediapipe as mp

from sport_vision.exercises.situp_counter import Landmark


def create_detector(model: Path, num_poses: int = 1):
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_poses=num_poses,
    )
    return mp.tasks.vision.PoseLandmarker.create_from_options(options)


def detect_landmarks(detector, frame, timestamp_ms: int) -> list[Landmark] | None:
    poses = detect_poses(detector, frame, timestamp_ms)
    return poses[0] if poses else None


def detect_poses(detector, frame, timestamp_ms: int) -> list[list[Landmark]]:
    height, width = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    poses = detector.detect_for_video(image, timestamp_ms).pose_landmarks
    return [
        [
            Landmark(
                point.x * width,
                point.y * height,
                point.visibility if 0 <= point.x < 1 and 0 <= point.y < 1 else 0.0,
            )
            for point in pose
        ]
        for pose in poses
    ]
