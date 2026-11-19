"""从 RepCount-A 引体向上视频提取训练特征并保留原始帧索引。"""

import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from math import isfinite
from multiprocessing import freeze_support
from pathlib import Path

from sport_vision.common.paths import DEFAULT_MODEL, ROOT
from sport_vision.common.ui_text import ChineseArgumentParser
from sport_vision.vision.pullup_features import (
    PullUpFeatureJob,
    extract_pullup_features,
    supplement_pullup_features,
)
from sport_vision.vision.single_pose import DirectMLPose


DEFAULT_FEATURES = ROOT / "output/training/pullup-repcount/features"


def _supplement(jobs, cpu_features, detector):
    failed = 0
    for number, job in enumerate(jobs, 1):
        cpu_path = cpu_features / job.output.parent.name / job.output.name
        try:
            before, after, changed = supplement_pullup_features(
                job.video, cpu_path, job.output, detector
            )
            print(
                f"[{number}/{len(jobs)}] {job.video.name}：手臂覆盖率 "
                f"{before:.1%} 至 {after:.1%}，补点 {changed} 帧",
                flush=True,
            )
        except Exception as error:
            print(f"[{number}/{len(jobs)}] {job.video.name} 补点失败：{error}", flush=True)
            failed += 1
    return int(failed > 0)


def main() -> int:
    parser = ChineseArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=ROOT / "videos/datasets/RepCount-A",
        help="含有下载清单的数据集目录",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="输出特征目录",
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="人体姿态模型路径")
    parser.add_argument("--fps", type=float, default=10, help="特征采样帧率")
    parser.add_argument("--workers", type=int, default=4, help="CPU 并行视频处理数")
    parser.add_argument(
        "--split",
        action="append",
        choices=("train", "valid", "test"),
        help="仅处理指定划分，可重复指定",
    )
    parser.add_argument("--dml-fallback", action="store_true", help="用 DirectML 补点生成独立特征")
    parser.add_argument(
        "--cpu-features",
        type=Path,
        default=DEFAULT_FEATURES,
        help="用于显卡补点的已有 CPU 特征目录",
    )
    args = parser.parse_args()
    if not isfinite(args.fps) or args.fps <= 0 or args.workers < 1:
        parser.error("采样帧率和并行视频处理数必须为正数。")
    if not args.model.is_file():
        parser.error(f"找不到人体姿态模型：{args.model}")

    feature_dir = args.output or (
        DEFAULT_FEATURES.with_name("features-dml") if args.dml_fallback else DEFAULT_FEATURES
    )

    manifest = args.dataset / "manifest.json"
    try:
        entries = json.loads(manifest.read_text(encoding="utf-8"))["entries"]
    except (KeyError, OSError, ValueError) as error:
        parser.error(f"无法读取数据集清单：{error}")

    jobs = []
    for entry in entries:
        if entry["action_type"] not in {"pull_up", "pullups", "pull_ups"}:
            continue
        if args.split and entry["split"] not in args.split:
            continue
        video = args.dataset / entry["video_path"]
        if not video.is_file():
            parser.error(f"找不到清单中的视频：{video}")
        output = feature_dir / entry["split"] / f"{video.stem}.npz"
        jobs.append(PullUpFeatureJob(video, output, args.model, args.fps))

    if not jobs:
        parser.error("清单中没有引体向上视频。")
    if args.dml_fallback:
        if feature_dir.resolve() == args.cpu_features.resolve():
            parser.error("显卡补点输出目录必须与 CPU 特征目录不同。")
        try:
            detector = DirectMLPose(args.model.parent)
        except (OSError, RuntimeError, ImportError) as error:
            parser.error(f"无法初始化 DirectML 补点：{error}")
        return _supplement(jobs, args.cpu_features, detector)
    failed = 0
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(extract_pullup_features, job): job for job in jobs}
        for number, future in enumerate(as_completed(futures), 1):
            job = futures[future]
            try:
                samples, decoded = future.result()
                print(
                    f"[{number}/{len(jobs)}] {job.video.name}：采样 {samples}/{decoded} 帧",
                    flush=True,
                )
            except Exception as error:
                print(f"[{number}/{len(jobs)}] {job.video.name} 提取失败：{error}", flush=True)
                failed += 1
    return int(failed > 0)


if __name__ == "__main__":
    freeze_support()
    raise SystemExit(main())
