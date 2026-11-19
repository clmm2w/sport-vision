"""从引体向上录像提取带原始帧索引的姿态与图像特征。"""

from dataclasses import dataclass
from math import floor
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import av
import cv2
import mediapipe as mp
import numpy as np

from sport_vision.vision.pose import create_detector
from sport_vision.vision.single_pose import DirectMLPose


FEATURE_VERSION = 1
APPEARANCE_SIZE = (32, 24)
INFERENCE_MAX_SIDE = 640
ARM_VISIBILITY = 0.35
MIN_CPU_COVERAGE = 0.35


@dataclass(frozen=True)
class PullUpFeatureJob:
    video: Path
    output: Path
    model: Path
    fps: float


def _sample_pose(detector, rgb, timestamp_ms):
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect_for_video(image, timestamp_ms).pose_landmarks
    if not result:
        missing = np.full((33, 4), np.nan, dtype=np.float32)
        missing[:, 3] = 0
        return missing
    return np.array(
        [
            (
                point.x,
                point.y,
                point.z,
                point.visibility if 0 <= point.x < 1 and 0 <= point.y < 1 else 0.0,
            )
            for point in result[0]
        ],
        dtype=np.float32,
    )


def _cache_key(job):
    video = job.video.stat()
    model = job.model.stat()
    return np.array(
        [
            FEATURE_VERSION,
            video.st_size,
            video.st_mtime_ns,
            model.st_size,
            model.st_mtime_ns,
        ],
        dtype=np.int64,
    )


def _read_cached(job, cache_key):
    if not job.output.is_file():
        return None
    try:
        with np.load(job.output, allow_pickle=False) as data:
            if data["sample_fps"].item() == job.fps and np.array_equal(
                data["cache_key"], cache_key
            ):
                return len(data["frame_index"]), int(data["decoded_frames"])
    except (BadZipFile, KeyError, OSError, ValueError):
        return None
    return None


def _write_features(output, data):
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = NamedTemporaryFile(dir=output.parent, suffix=".part", delete=False)
    temporary_path = Path(temporary.name)
    try:
        with temporary:
            np.savez_compressed(temporary, **data)
        temporary_path.replace(output)
    finally:
        temporary_path.unlink(missing_ok=True)


def _display_geometry(frame):
    rotation = round(frame.rotation / 90) % 4
    source_size = frame.width, frame.height
    display_size = source_size[::-1] if rotation % 2 else source_size
    scale = min(1.0, INFERENCE_MAX_SIDE / max(source_size))
    width, height = (max(1, round(side * scale)) for side in source_size)
    return display_size, (width, height, rotation)


def _display_image(frame, geometry, color):
    width, height, rotation = geometry
    image = frame.reformat(width=width, height=height, format=color).to_ndarray()
    return np.ascontiguousarray(np.rot90(image, rotation)) if rotation else image


def extract_pullup_features(job: PullUpFeatureJob) -> tuple[int, int]:
    """返回采样和解码帧数，复用与视频、模型、采样配置匹配的缓存。"""
    cache_key = _cache_key(job)
    cached = _read_cached(job, cache_key)
    if cached is not None:
        return cached

    cv2.setNumThreads(1)
    poses, appearances, indices, timestamps = [], [], [], []
    decoded_frames, next_sample, last_ms = 0, 0, -1
    start_time = None
    with av.open(job.video) as container, create_detector(job.model) as detector:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 1
        rate = float(stream.average_rate or 30)
        for index, frame in enumerate(container.decode(stream)):
            decoded_frames = index + 1
            if start_time is None:
                start_time = frame.time or 0.0
                frame_size, geometry = _display_geometry(frame)
            timestamp = frame.time - start_time if frame.time is not None else index / rate
            sample = floor((timestamp + 1e-7) * job.fps)
            if sample < next_sample:
                continue
            next_sample = sample + 1
            timestamp_ms = max(last_ms + 1, round(timestamp * 1000))
            last_ms = timestamp_ms
            rgb = _display_image(frame, geometry, "rgb24")
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            appearance = cv2.resize(gray, APPEARANCE_SIZE, interpolation=cv2.INTER_AREA)
            poses.append(_sample_pose(detector, rgb, timestamp_ms))
            appearances.append(appearance.ravel())
            indices.append(index)
            timestamps.append(timestamp)

    if not indices:
        raise ValueError(f"无法读取视频画面：{job.video}")
    _write_features(
        job.output,
        dict(
            frame_index=np.array(indices, dtype=np.int32),
            timestamps=np.array(timestamps, dtype=np.float64),
            pose=np.stack(poses),
            appearance=np.stack(appearances),
            frame_size=np.array(frame_size, dtype=np.int32),
            decoded_frames=decoded_frames,
            sample_fps=job.fps,
            cache_key=cache_key,
        ),
    )
    return len(indices), decoded_frames


def _arm_confidence(pose):
    left = np.min(pose[..., [11, 13, 15], 3], axis=-1)
    right = np.min(pose[..., [12, 14, 16], 3], axis=-1)
    return np.maximum(left, right)


def supplement_pullup_features(
    video: Path, cpu_features: Path, output: Path, detector: DirectMLPose
) -> tuple[float, float, int]:
    """仅对 CPU 覆盖不足的视频补点，返回补点前后手臂覆盖率及替换帧数。"""
    if cpu_features.resolve() == output.resolve():
        raise ValueError("显卡补点输出必须使用不同于 CPU 特征的路径。")
    with np.load(cpu_features, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    pose = data["pose"]
    confidence = _arm_confidence(pose)
    reliable = confidence >= ARM_VISIBILITY
    cpu_coverage = float(reliable.mean())
    if cpu_coverage >= MIN_CPU_COVERAGE:
        if not output.exists():
            output.parent.mkdir(parents=True, exist_ok=True)
            try:
                output.hardlink_to(cpu_features)
                return cpu_coverage, cpu_coverage, 0
            except OSError:
                pass
        elif output.samefile(cpu_features):
            return cpu_coverage, cpu_coverage, 0
        _write_features(output, data)
        return cpu_coverage, cpu_coverage, 0

    detector.reset_tracking()
    pending = iter(np.flatnonzero(~reliable))
    sample = next(pending, None)
    changed = 0
    last_ms = -1
    with av.open(video) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 1
        for index, frame in enumerate(container.decode(stream)):
            if index == 0:
                _, geometry = _display_geometry(frame)
            if sample is None:
                break
            if index != data["frame_index"][sample]:
                continue
            image = _display_image(frame, geometry, "bgr24")
            height, width = image.shape[:2]
            timestamp_ms = max(last_ms + 1, round(data["timestamps"][sample] * 1000))
            last_ms = timestamp_ms
            poses = detector.detect(image, timestamp_ms)
            if poses:
                candidate = np.array(
                    [
                        (point.x / width, point.y / height, 0.0, point.visibility)
                        for point in poses[0]
                    ],
                    dtype=np.float32,
                )
                if _arm_confidence(candidate) > confidence[sample]:
                    pose[sample] = candidate
                    changed += 1
            sample = next(pending, None)
    if sample is not None:
        raise ValueError(f"视频帧数与缓存特征不匹配：{video}")
    _write_features(output, data)
    return cpu_coverage, float((_arm_confidence(pose) >= ARM_VISIBILITY).mean()), changed
