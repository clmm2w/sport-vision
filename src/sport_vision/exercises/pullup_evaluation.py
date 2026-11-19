"""RepCount-A 引体向上计数基线与逐片评估。"""

from math import floor, isfinite
from operator import index
import re
from statistics import mean, median


def _count(value):
    try:
        result = index(value)
    except TypeError as error:
        raise ValueError("计数必须是非负整数") from error
    if result < 0:
        raise ValueError("计数必须是非负整数")
    return result


def count_metrics(expected, predicted):
    """计算完全正确率、差值不超过一次的比例、平均误差及归一化误差。"""
    pairs = [
        (_count(truth), _count(estimate))
        for truth, estimate in zip(expected, predicted, strict=True)
    ]
    if not pairs:
        raise ValueError("没有可评估的视频")

    errors = [estimate - truth for truth, estimate in pairs]
    absolute_errors = [abs(error) for error in errors]
    exact = absolute_errors.count(0) / len(pairs)
    within_one = sum(error <= 1 for error in absolute_errors) / len(pairs)
    return {
        "samples": len(pairs),
        "exact_accuracy": exact,
        "exact_accuracy_pct": exact * 100,
        "within_one_accuracy": within_one,
        "within_one_accuracy_pct": within_one * 100,
        "mae": mean(absolute_errors),
        "normalized_mae": mean(abs(estimate - truth) / max(1, truth) for truth, estimate in pairs),
        "bias": mean(errors),
        "over_count": sum(error > 0 for error in errors),
        "under_count": sum(error < 0 for error in errors),
    }


def _prefix(video_id):
    match = re.match(r"^(stu\d+(?=_)|[a-z]+)", video_id, flags=re.IGNORECASE)
    return match.group().lower() if match else "unknown"


def evaluate_counts(entries, predictions):
    """评估同一批片段。文件名前缀仅用于观察误差分布。"""
    entries = list(entries)
    video_ids = {entry["video_id"] for entry in entries}
    if len(entries) != len(video_ids) or video_ids != predictions.keys():
        raise ValueError("预测必须与清单中的视频编号一一对应")

    grouped = {}
    videos = []
    for entry in entries:
        video_id = entry["video_id"]
        truth = _count(entry["count"])
        estimate = _count(predictions[video_id])
        prefix = _prefix(video_id)
        row = {
            "video_id": video_id,
            "source_prefix": prefix,
            "expected": truth,
            "predicted": estimate,
            "error": estimate - truth,
            "absolute_error": abs(estimate - truth),
        }
        grouped.setdefault(prefix, []).append(row)
        videos.append(row)

    return {
        "overall": _metrics_for_rows(videos),
        "by_source_prefix": {
            prefix: _metrics_for_rows(rows) for prefix, rows in sorted(grouped.items())
        },
        "videos": videos,
    }


def _metrics_for_rows(rows):
    return count_metrics((row["expected"] for row in rows), (row["predicted"] for row in rows))


def _duration(entry):
    duration = float(entry["video"]["duration"])
    if not isfinite(duration) or duration <= 0:
        raise ValueError("视频时长必须是正数")
    return duration


def fit_baselines(train_entries):
    """仅用原始训练集的总数与视频时长拟合两种计数基线。"""
    train_entries = list(train_entries)
    if not train_entries or any(entry["split"] != "train" for entry in train_entries):
        raise ValueError("基线拟合只接受非空的原始训练集")
    counts = [_count(entry["count"]) for entry in train_entries]
    return {
        "median_count": float(median(counts)),
        "duration_rate": median(
            count / _duration(entry) for count, entry in zip(counts, train_entries, strict=True)
        ),
    }


def predict_baselines(model, entries):
    """用已拟合的基线计数，预测时仅访问视频编号和时长。"""
    entries = list(entries)
    return {
        "median_count": {
            entry["video_id"]: floor(model["median_count"] + 0.5) for entry in entries
        },
        "duration_rate": {
            entry["video_id"]: floor(model["duration_rate"] * _duration(entry) + 0.5)
            for entry in entries
        },
    }
