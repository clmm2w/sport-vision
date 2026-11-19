"""训练并评估离线引体向上计数模型。"""

from dataclasses import dataclass
import csv
import json
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from sport_vision.common.paths import ROOT
from sport_vision.exercises.pullup_evaluation import (
    evaluate_counts,
    fit_baselines,
    predict_baselines,
)
from sport_vision.exercises.pullup_model import (
    VideoSignals,
    activity_targets,
    cycle_targets,
    extract_blocks,
    fit_count_model,
    predict_count,
    prepare_signals,
)


DATASET_DIR = ROOT / "videos/datasets/RepCount-A"
TRAINING_DIR = ROOT / "output/training/pullup-repcount"
FEATURES_DIR = TRAINING_DIR / "features"
DML_FEATURES_DIR = TRAINING_DIR / "features-dml"
MODEL_FILE = TRAINING_DIR / "model.json"
REPORT_FILE = TRAINING_DIR / "evaluation.json"
MODEL_VERSION = 2
PULLUP_TYPES = {"pull_up", "pull_ups", "pullups"}
FEATURE_SETS = ("appearance", "fusion")
BLOCK_SECONDS = (8.0, 12.0, 16.0)
REGULARIZATION = (0.1, 1.0, 10.0)


@dataclass(frozen=True)
class Clip:
    entry: dict
    cycle_bounds: tuple[int, ...]
    signals: VideoSignals
    sample_fps: float

    @property
    def duration(self):
        return self.entry["video"]["duration"]


def _load_features(path: Path):
    with np.load(path, allow_pickle=False) as archive:
        timestamps = archive["timestamps"]
        sample_fps = float(archive["sample_fps"].item())
        decoded_frames = int(archive["decoded_frames"].item())
        if not isfinite(sample_fps) or sample_fps <= 0 or decoded_frames < 1:
            raise ValueError(f"特征的采样帧率或解码帧数无效：{path}")
        if timestamps.ndim != 1 or not timestamps.size or not np.isfinite(timestamps).all():
            raise ValueError(f"特征缺少有效时间戳：{path}")
        duration = float(timestamps[-1] - timestamps[0]) + 1 / sample_fps
        if duration <= 0:
            raise ValueError(f"视频时长无效：{path}")
        return prepare_signals(archive), sample_fps, duration, decoded_frames


def _load_split(dataset: Path, features: Path, split: str):
    clips = []
    annotation = dataset / "annotations" / f"{split}.csv"
    with annotation.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        columns = reader.fieldnames or []
        cycle_columns = sorted(
            (key for key in columns if key.startswith("L") and key[1:].isdigit()),
            key=lambda key: int(key[1:]),
        )
        if not {"type", "name", "count"}.issubset(columns) or not cycle_columns:
            raise ValueError(f"标注缺少动作类型、视频名、总次数或周期帧列：{annotation}")
        for row in reader:
            if row["type"] not in PULLUP_TYPES:
                continue
            name = row["name"]
            if not name or Path(name).name != name or Path(name).suffix.lower() != ".mp4":
                raise ValueError(f"标注中的视频名无效：{name}")
            video_id = Path(name).stem
            signals, sample_fps, duration, decoded_frames = _load_features(
                features / split / f"{video_id}.npz"
            )
            count = int(row["count"])
            bounds = tuple(int(row[key]) for key in cycle_columns if row[key])
            cycles = tuple(zip(bounds[::2], bounds[1::2], strict=False))
            if (
                count < 0
                or len(bounds) != count * 2
                or any(not 0 <= start < end <= decoded_frames for start, end in cycles)
                or any(left > right for left, right in zip(bounds, bounds[1:]))
            ):
                raise ValueError(f"周期标注与视频帧数或总次数不一致：{name}")
            clips.append(
                Clip(
                    entry={
                        "video_id": video_id,
                        "split": split,
                        "count": count,
                        "video": {"duration": duration},
                    },
                    cycle_bounds=bounds,
                    signals=signals,
                    sample_fps=sample_fps,
                )
            )
    if not clips:
        raise ValueError(f"标注中没有引体向上视频：{annotation}")
    if len(set(_ids(clips))) != len(clips):
        raise ValueError(f"标注中有重复视频名：{annotation}")
    return clips


def _ids(clips):
    return [clip.entry["video_id"] for clip in clips]


def _blocks(clips, seconds):
    return [extract_blocks(clip.signals, clip.duration, seconds) for clip in clips]


def _predictions(model, clips, blocks):
    return {
        clip.entry["video_id"]: predict_count(model, item)
        for clip, item in zip(clips, blocks, strict=True)
    }


def _selection_key(metrics):
    return metrics["mae"], -metrics["exact_accuracy"], -metrics["within_one_accuracy"]


def train_model(dataset: Path, features: Path, *, dml_fallback: bool = False):
    """使用原始训练集拟合权重并仅按验证集计数误差选定方案。"""
    train = _load_split(dataset, features, "train")
    valid = _load_split(dataset, features, "valid")
    train_ids, valid_ids = _ids(train), _ids(valid)
    if set(train_ids).intersection(valid_ids):
        raise ValueError("训练集与验证集包含同名视频")
    sample_rates = {clip.sample_fps for clip in (*train, *valid)}
    if len(sample_rates) != 1:
        raise ValueError("训练集与验证集特征的采样帧率须一致")
    train_entries = [clip.entry for clip in train]
    valid_entries = [clip.entry for clip in valid]
    baselines = fit_baselines(train_entries)
    candidates = []
    best = {}
    for seconds in BLOCK_SECONDS:
        train_blocks, valid_blocks = _blocks(train, seconds), _blocks(valid, seconds)
        targets = [
            cycle_targets(clip.signals, clip.duration, blocks.boundaries, clip.cycle_bounds)
            for clip, blocks in zip(train, train_blocks, strict=True)
        ]
        active_seconds = None
        if seconds == 8:
            active_seconds = [
                activity_targets(clip.signals, clip.duration, blocks.boundaries, clip.cycle_bounds)
                for clip, blocks in zip(train, train_blocks, strict=True)
            ]
        for feature_set in FEATURE_SETS:
            variants = [(feature_set, strength, None) for strength in REGULARIZATION]
            if active_seconds is not None:
                variants.append((f"{feature_set}_activity", 10.0, active_seconds))
            for name, strength, activity in variants:
                model = fit_count_model(
                    train_blocks,
                    targets,
                    feature_set=feature_set,
                    regularization=strength,
                    active_seconds=activity,
                )
                predicted = _predictions(model, valid, valid_blocks)
                scores = evaluate_counts(valid_entries, predicted)["overall"]
                candidate = {
                    "block_seconds": seconds,
                    "feature_set": feature_set,
                    "method": name,
                    "regularization": strength,
                    "validation": scores,
                }
                candidates.append(candidate)
                incumbent = best.get(name)
                if incumbent is None or _selection_key(scores) < _selection_key(
                    incumbent["validation"]
                ):
                    best[name] = {**candidate, "model": model}

    selected = min(best, key=lambda name: _selection_key(best[name]["validation"]))
    return {
        "version": MODEL_VERSION,
        "dataset": "RepCount-A",
        "sample_fps": sample_rates.pop(),
        "dml_fallback": dml_fallback,
        "split_ids": {"train": train_ids, "valid": valid_ids},
        "baselines": baselines,
        "validation_baselines": {
            name: evaluate_counts(valid_entries, predictions)["overall"]
            for name, predictions in predict_baselines(baselines, valid_entries).items()
        },
        "selection": {
            "metric_order": ["mae", "exact_accuracy", "within_one_accuracy"],
            "candidates": candidates,
            "selected_feature_set": selected,
        },
        "models": best,
    }


def evaluate_model(dataset: Path, features: Path, artifact: dict):
    """用已选定的权重和训练基线评估原始测试集。"""
    test = _load_split(dataset, features, "test")
    used_ids = set(artifact["split_ids"]["train"]) | set(artifact["split_ids"]["valid"])
    if used_ids.intersection(_ids(test)):
        raise ValueError("测试集与训练或验证集包含同名视频")
    if any(clip.sample_fps != artifact["sample_fps"] for clip in test):
        raise ValueError("测试集特征的采样帧率与计数模型不一致")
    test_entries = [clip.entry for clip in test]
    predictions = predict_baselines(artifact["baselines"], test_entries)
    for name, fitted in artifact["models"].items():
        predictions[name] = _predictions(
            fitted["model"], test, _blocks(test, fitted["block_seconds"])
        )
    return {
        "dataset": artifact["dataset"],
        "split": "test",
        "split_sizes": {
            **{key: len(ids) for key, ids in artifact["split_ids"].items()},
            "test": len(test),
        },
        "selected_feature_set": artifact["selection"]["selected_feature_set"],
        "dml_fallback": artifact["dml_fallback"],
        "methods": {
            name: evaluate_counts(test_entries, pred) for name, pred in predictions.items()
        },
    }


def predict_archive(features: Path, artifact: dict) -> int:
    """用选定的权重预测单个视频的动作总次数。"""
    signals, sample_fps, duration, _ = _load_features(features)
    if sample_fps != artifact["sample_fps"]:
        raise ValueError("视频特征的采样帧率与计数模型不一致")
    fitted = artifact["models"][artifact["selection"]["selected_feature_set"]]
    blocks = extract_blocks(signals, duration, fitted["block_seconds"])
    return predict_count(fitted["model"], blocks)


def load_model(path: Path):
    model = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(model, dict) or model.get("version") != MODEL_VERSION:
        raise ValueError(f"不支持的引体向上计数模型版本：{path}")
    return model


def write_result(path: Path, result: dict):
    """在完整写出模型或报告后替换目标文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, suffix=".part", delete=False
    ) as temporary:
        temporary_path = Path(temporary.name)
        try:
            json.dump(result, temporary, indent=2, ensure_ascii=False, allow_nan=False)
            temporary.write("\n")
            temporary.close()
            temporary_path.replace(path)
        finally:
            temporary.close()
            temporary_path.unlink(missing_ok=True)
