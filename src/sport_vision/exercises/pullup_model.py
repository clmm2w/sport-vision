"""基于视频运动周期和人体姿态的离线引体向上计数。"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import ceil, floor

import numpy as np


@dataclass(frozen=True)
class VideoSignals:
    timestamps: np.ndarray
    frame_index: np.ndarray
    decoded_frames: int
    appearance: np.ndarray
    pose: np.ndarray


@dataclass(frozen=True)
class BlockFeatures:
    boundaries: np.ndarray
    appearance: np.ndarray
    pose: np.ndarray

    @property
    def durations(self):
        return np.diff(self.boundaries)


def _mean_available(left, right):
    left_valid = np.isfinite(left)
    right_valid = np.isfinite(right)
    valid = left_valid.astype(np.int8) + right_valid
    values = np.where(left_valid, left, 0) + np.where(right_valid, right, 0)
    return np.divide(values, valid, out=np.full_like(values, np.nan), where=valid > 0)


def _pose_signals(pose, aspect_ratio):
    points = np.where(pose[..., 3:] >= 0.4, pose[..., :2], np.nan)
    points = points * np.array([aspect_ratio, 1])
    shoulder = points[:, [11, 12]]
    elbow = points[:, [13, 14]]
    wrist = points[:, [15, 16]]
    hip = points[:, [23, 24]]
    torso_lengths = np.linalg.norm(shoulder - hip, axis=-1)
    measured_scale = torso_lengths[np.isfinite(torso_lengths) & (torso_lengths > 0.02)]
    scale = float(np.median(measured_scale)) if len(measured_scale) else 1.0

    upper = shoulder - elbow
    forearm = wrist - elbow
    norms = np.linalg.norm(upper, axis=-1) * np.linalg.norm(forearm, axis=-1)
    elbow_cos = np.divide(
        (upper * forearm).sum(axis=-1),
        norms,
        out=np.full_like(norms, np.nan),
        where=norms > 1e-8,
    )
    shoulder_wrist = (shoulder[..., 1] - wrist[..., 1]) / scale
    head_wrist = (points[:, 0, 1, None] - wrist[..., 1]) / scale
    hip_wrist = (hip[..., 1] - wrist[..., 1]) / scale
    bilateral = [
        _mean_available(pair[:, 0], pair[:, 1])
        for pair in (shoulder_wrist, elbow_cos, head_wrist, hip_wrist, shoulder[..., 1] / scale)
    ]
    return np.column_stack([*bilateral, shoulder_wrist, elbow_cos])


def prepare_signals(archive: Mapping[str, np.ndarray]) -> VideoSignals:
    timestamps = np.asarray(archive["timestamps"], dtype=np.float64)
    frame_index = np.asarray(archive["frame_index"], dtype=np.int64)
    decoded_frames = int(np.asarray(archive["decoded_frames"]).item())
    pose = np.asarray(archive["pose"], dtype=np.float32)
    appearance = np.asarray(archive["appearance"], dtype=np.float32)
    width, height = np.asarray(archive["frame_size"]).tolist()
    count = len(timestamps)
    if (
        count == 0
        or timestamps.shape != (count,)
        or frame_index.shape != (count,)
        or not np.isfinite(timestamps).all()
        or np.any(np.diff(timestamps) <= 0)
        or np.any(np.diff(frame_index) <= 0)
        or frame_index[0] < 0
        or decoded_frames <= frame_index[-1]
        or width <= 0
        or height <= 0
        or pose.shape != (count, 33, 4)
        or appearance.shape != (count, 768)
        or not np.isfinite(appearance).all()
    ):
        raise ValueError("视频特征的尺寸、时间戳或帧索引无效。")

    # Preserve texture motion while reducing sensitivity to changes in overall exposure.
    thumbnails = appearance.reshape(count, 12, 2, 16, 2).mean(axis=(2, 4)) / 255
    thumbnails = thumbnails.reshape(count, -1)
    thumbnails -= 0.75 * thumbnails.mean(axis=1, keepdims=True)
    return VideoSignals(
        timestamps - timestamps[0],
        frame_index,
        decoded_frames,
        thumbnails,
        _pose_signals(pose, width / height),
    )


def _motion_matrix(values, fps):
    """插补短暂缺失，长时间缺失区间维持零权重。"""
    indices = np.arange(len(values))
    signal = np.zeros_like(values, dtype=np.float64)
    valid = np.isfinite(values)
    for column in range(values.shape[1]):
        good = indices[valid[:, column]]
        if len(good) < 3:
            continue
        observed = values[good, column]
        center = np.median(observed)
        scale = np.std(observed)
        if scale < 1e-5:
            continue
        nearest = np.minimum(
            indices - np.maximum.accumulate(np.where(valid[:, column], indices, -len(indices))),
            np.minimum.accumulate(np.where(valid[:, column], indices, 2 * len(indices))[::-1])[::-1]
            - indices,
        )
        interpolated = np.interp(indices, good, (observed - center) / scale).clip(-3, 3)
        signal[:, column] = np.where(nearest <= max(1, 0.2 * fps), interpolated, 0)
    return signal


def _period_features(signal, fps):
    size = len(signal)
    minimum = max(2, round(0.35 * fps))
    maximum = min(round(5.0 * fps), size // 2)
    if maximum - minimum < 2 or not np.any(signal):
        return np.zeros(7)

    centered = signal - signal.mean(axis=0)
    fft_size = 1 << (2 * size - 1).bit_length()
    power = np.square(np.abs(np.fft.rfft(centered, fft_size, axis=0))).sum(axis=1)
    dots = np.fft.irfft(power, fft_size)[minimum : maximum + 1]
    energy = np.r_[0, np.cumsum(np.square(centered).sum(axis=1))]
    lags = np.arange(minimum, maximum + 1)
    norms = np.sqrt(np.maximum(0, energy[size - lags] * (energy[-1] - energy[lags])))
    correlation = np.divide(dots, norms, out=np.zeros_like(dots), where=norms > 1e-8)
    local_peaks = (
        np.flatnonzero(
            (correlation[1:-1] >= correlation[:-2]) & (correlation[1:-1] > correlation[2:])
        )
        + 1
    )
    if len(local_peaks):
        strongest = correlation[local_peaks].max()
        # Earlier peaks of comparable strength reduce half-cadence errors.
        plausible = local_peaks[correlation[local_peaks] >= max(0.05, strongest * 0.85)]
        best = int(plausible[0]) if len(plausible) else int(local_peaks[0])
        strength = max(0.0, correlation[best])
        rate = fps / lags[best]
    else:
        strength = rate = 0.0

    frequencies = np.fft.rfftfreq(fft_size, 1 / fps)
    band = (frequencies >= 0.2) & (frequencies <= 2.8)
    if not np.any(band):
        return np.array([rate, strength, rate * strength, 0, 0, 0, 0])
    band_power = power[band]
    peak = int(band_power.argmax())
    frequency = frequencies[band][peak]
    concentration = band_power[max(0, peak - 1) : peak + 2].sum() / max(band_power.sum(), 1e-8)
    active_power = band_power.sum() / max(power.sum(), 1e-8)
    return np.array(
        [
            rate,
            strength,
            rate * strength,
            frequency,
            concentration,
            frequency * concentration,
            active_power,
        ]
    )


def _peak_rate(signal, fps):
    if len(signal) < 5 or not np.any(signal):
        return 0.0
    smooth = np.convolve(signal, [0.25, 0.5, 0.25], mode="valid")
    distance = max(2, round(0.45 * fps))
    span = max(2, round(1.0 * fps))
    counts = []
    for direction in (1, -1):
        trace = smooth * direction
        local = np.flatnonzero((trace[1:-1] > trace[:-2]) & (trace[1:-1] >= trace[2:])) + 1
        peaks = [
            index
            for index in local
            if trace[index] > 0.05
            and trace[index]
            - max(
                trace[max(0, index - span) : index].min(), trace[index + 1 : index + span + 1].min()
            )
            >= 0.45
        ]
        accepted = []
        for index in sorted(peaks, key=lambda point: trace[point], reverse=True):
            if all(abs(index - other) >= distance for other in accepted):
                accepted.append(index)
        counts.append(len(accepted))
    return float(np.mean(counts) * fps / len(signal))


def _summarize(appearance, pose, timestamps):
    fps = (len(timestamps) - 1) / (timestamps[-1] - timestamps[0]) if len(timestamps) > 1 else 10
    frames = appearance - np.median(appearance, axis=0)
    movement = np.diff(frames, axis=0)
    pixel_spread = float(np.sqrt(np.square(frames).mean()))
    motion_spread = float(np.sqrt(np.square(movement).mean())) if len(movement) else 0.0
    image_features = np.r_[
        _period_features(frames, fps),
        _period_features(movement, fps),
        pixel_spread,
        motion_spread,
    ]
    body_motion = _motion_matrix(pose, fps)
    peak_rates = [_peak_rate(body_motion[:, index], fps) for index in range(4)]
    arms_observed = np.isfinite(pose[:, 0])
    arms_up = (pose[:, 0] > 0.12).sum() / max(1, arms_observed.sum())
    pose_features = np.r_[
        _period_features(body_motion, fps),
        _period_features(np.diff(body_motion, axis=0), fps),
        peak_rates,
        np.isfinite(pose[:, :4]).mean(axis=0),
        arms_up,
    ]
    return image_features, pose_features


def extract_blocks(signals: VideoSignals, duration: float, block_seconds: float) -> BlockFeatures:
    if (
        not np.isfinite(duration)
        or duration <= 0
        or not np.isfinite(block_seconds)
        or block_seconds <= 0
    ):
        raise ValueError("视频时长和计数窗口长度必须为正数。")
    boundaries = np.linspace(0, duration, max(1, ceil(duration / block_seconds)) + 1)
    global_image, global_pose = _summarize(signals.appearance, signals.pose, signals.timestamps)
    image_blocks = []
    pose_blocks = []
    for left, right in zip(boundaries[:-1], boundaries[1:], strict=True):
        start = int(np.searchsorted(signals.timestamps, left - 1.25))
        stop = int(np.searchsorted(signals.timestamps, right + 1.25))
        stop = max(stop, min(len(signals.timestamps), start + 1))
        start = min(start, stop - 1)
        span = slice(start, stop)
        image, pose = _summarize(
            signals.appearance[span], signals.pose[span], signals.timestamps[span]
        )
        image_blocks.append(np.r_[duration, image, global_image])
        pose_blocks.append(np.r_[pose, global_pose])
    return BlockFeatures(boundaries, np.asarray(image_blocks), np.asarray(pose_blocks))


def cycle_targets(
    signals: VideoSignals, duration: float, boundaries: np.ndarray, cycle_bounds: Sequence[int]
) -> np.ndarray:
    """按原始帧号对齐标注，将每次重复按重叠时长分配到计数窗口。"""
    overlaps, lengths = _cycle_overlaps(signals, duration, boundaries, cycle_bounds)
    return (overlaps / lengths).sum(axis=1)


def activity_targets(
    signals: VideoSignals, duration: float, boundaries: np.ndarray, cycle_bounds: Sequence[int]
) -> np.ndarray:
    """计算各窗口被标注动作周期覆盖的秒数。"""
    overlaps, _ = _cycle_overlaps(signals, duration, boundaries, cycle_bounds)
    return overlaps.sum(axis=1)


def _cycle_overlaps(signals, duration, boundaries, cycle_bounds):
    raw = np.asarray(cycle_bounds, dtype=np.int64)
    if len(raw) % 2 or np.any(raw < 0) or np.any(raw > signals.decoded_frames):
        raise ValueError("逐次标注的原始帧索引无效。")
    anchors = np.r_[signals.frame_index, signals.decoded_frames]
    times = np.r_[signals.timestamps, duration]
    intervals = np.interp(raw, anchors, times).reshape(-1, 2)
    start, stop = intervals.T
    if np.any(stop <= start):
        raise ValueError("逐次标注的结束帧必须晚于起始帧。")
    overlaps = np.minimum(boundaries[1:, None], stop) - np.maximum(boundaries[:-1, None], start)
    return np.maximum(overlaps, 0), stop - start


def _design(blocks, feature_set):
    if feature_set == "appearance":
        return blocks.appearance
    if feature_set == "fusion":
        return np.column_stack((blocks.appearance, blocks.pose))
    raise ValueError("未知的计数模型特征组合。")


def fit_count_model(
    blocks: Sequence[BlockFeatures],
    targets: Sequence[np.ndarray],
    *,
    feature_set: str,
    regularization: float,
    active_seconds: Sequence[np.ndarray] | None = None,
) -> dict:
    """训练带正则化的重复速率回归，每段训练视频的总权重相同。"""
    features = np.concatenate([_design(clip, feature_set) for clip in blocks])
    durations = np.concatenate([clip.durations for clip in blocks])
    counts = np.concatenate(targets)
    weights = np.concatenate([clip.durations / clip.boundaries[-1] for clip in blocks])
    model = {"feature_set": feature_set, "regularization": regularization}
    if active_seconds is None:
        model.update(_fit_ridge(features, counts / durations, weights, regularization))
        return model

    active = np.concatenate(active_seconds)
    fractions = (active / durations).clip(0, 1)
    model["activity"] = _fit_ridge(features, fractions, weights, regularization)
    observed = active > 1e-6
    model.update(
        _fit_ridge(
            features[observed],
            counts[observed] / active[observed],
            (weights * fractions)[observed],
            regularization,
        )
    )
    return model


def _fit_ridge(features, targets, weights, regularization):
    mean = np.average(features, axis=0, weights=weights)
    scale = np.sqrt(np.average(np.square(features - mean), axis=0, weights=weights))
    scale = np.maximum(scale, 1e-4)
    design = (features - mean) / scale
    intercept = float(np.average(targets, weights=weights))
    weighted = design * np.sqrt(weights[:, None])
    penalty = regularization * np.eye(design.shape[1])
    coefficients = np.linalg.solve(
        weighted.T @ weighted + penalty, design.T @ (weights * (targets - intercept))
    )
    return {
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "intercept": intercept,
        "coefficients": coefficients.tolist(),
    }


def predict_count(model: dict, blocks: BlockFeatures) -> int:
    features = _design(blocks, model["feature_set"])
    rates = _predict_ridge(model, features).clip(0, 3.5)
    if "activity" in model:
        rates *= _predict_ridge(model["activity"], features).clip(0, 1)
    return floor(float(rates @ blocks.durations) + 0.5)


def _predict_ridge(model, features):
    design = (features - model["mean"]) / model["scale"]
    return design @ model["coefficients"] + model["intercept"]
