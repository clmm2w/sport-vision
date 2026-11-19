"""训练、评估或使用离线引体向上计数模型。"""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from sport_vision.application.pullup_training import (
    DATASET_DIR,
    DML_FEATURES_DIR,
    FEATURES_DIR,
    MODEL_FILE,
    REPORT_FILE,
    evaluate_model,
    load_model,
    predict_archive,
    train_model,
    write_result,
)
from sport_vision.common.paths import DEFAULT_MODEL
from sport_vision.common.ui_text import ChineseArgumentParser


METHOD_NAMES = {
    "appearance": "图像时序",
    "fusion": "图像与姿态融合",
    "appearance_activity": "图像时序与动作区间估计",
    "fusion_activity": "图像、姿态与动作区间估计",
    "median_count": "训练集次数中位数基线",
    "duration_rate": "时长与次数比基线",
}


def _add_dataset_options(parser):
    parser.add_argument("--dataset", type=Path, default=DATASET_DIR, help="数据集目录")
    parser.add_argument("--features", type=Path, help="覆盖默认的特征目录")


def _features_path(args, dml_fallback):
    return args.features or (DML_FEATURES_DIR if dml_fallback else FEATURES_DIR)


def _print_scores(name, scores):
    print(
        f"{METHOD_NAMES[name]}　"
        f"完全正确率 {scores['exact_accuracy_pct']:.2f}%　"
        f"误差不超过 1 次 {scores['within_one_accuracy_pct']:.2f}%　"
        f"平均绝对误差 {scores['mae']:.2f} 次"
    )


def _predict(args, model):
    if args.features is not None:
        return predict_archive(args.features, model)

    from sport_vision.vision.pullup_features import PullUpFeatureJob, extract_pullup_features

    with TemporaryDirectory() as directory:
        features = Path(directory) / "video.npz"
        extract_pullup_features(
            PullUpFeatureJob(args.video, features, args.pose_model, model["sample_fps"])
        )
        if model["dml_fallback"]:
            from sport_vision.vision.pullup_features import supplement_pullup_features
            from sport_vision.vision.single_pose import DirectMLPose

            supplemented = features.with_name("supplemented.npz")
            detector = DirectMLPose(args.pose_model.parent)
            supplement_pullup_features(args.video, features, supplemented, detector)
            features = supplemented
        return predict_archive(features, model)


def main(argv=None):
    parser = ChineseArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True, metavar="命令")
    train = commands.add_parser("train", help="拟合训练集并用验证集选定模型")
    _add_dataset_options(train)
    train.add_argument("--model", type=Path, default=MODEL_FILE, help="计数模型输出文件")
    train.add_argument("--dml-fallback", action="store_true", help="使用低覆盖时经显卡补点的特征")

    evaluate = commands.add_parser("evaluate", help="使用已保存的模型评估原始测试集")
    _add_dataset_options(evaluate)
    evaluate.add_argument("--model", type=Path, default=MODEL_FILE, help="计数模型文件")
    evaluate.add_argument("--report", type=Path, default=REPORT_FILE, help="逐片评估报告")

    predict = commands.add_parser("predict", help="估计一段视频的引体向上总次数")
    predict.add_argument("--model", type=Path, default=MODEL_FILE, help="计数模型文件")
    predict.add_argument("--pose-model", type=Path, default=DEFAULT_MODEL, help="人体姿态模型文件")
    source = predict.add_mutually_exclusive_group(required=True)
    source.add_argument("--features", type=Path, help="单段视频的特征 NPZ 文件")
    source.add_argument("--video", type=Path, help="引体向上视频文件")
    args = parser.parse_args(argv)

    try:
        if args.command == "train":
            model = train_model(
                args.dataset,
                _features_path(args, args.dml_fallback),
                dml_fallback=args.dml_fallback,
            )
            write_result(args.model, model)
            selected = model["selection"]["selected_feature_set"]
            print(f"验证集选定模型　{METHOD_NAMES[selected]}")
            _print_scores(selected, model["models"][selected]["validation"])
            print(f"模型已保存　{args.model}")
        elif args.command == "evaluate":
            model = load_model(args.model)
            report = evaluate_model(
                args.dataset, _features_path(args, model["dml_fallback"]), model
            )
            write_result(args.report, report)
            print(f"测试集共 {report['split_sizes']['test']} 段视频")
            for name, results in report["methods"].items():
                _print_scores(name, results["overall"])
            print(f"逐片评估已保存　{args.report}")
        else:
            count = _predict(args, load_model(args.model))
            print(f"离线估计　{count} 次引体向上")
    except (KeyError, OSError, RuntimeError, ValueError) as error:
        print(f"无法完成引体向上计数任务　{error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
