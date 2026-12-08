"""单人跳绳现场测试与录像分析入口。"""

from dataclasses import asdict
import json
import logging
from math import isfinite
from multiprocessing import freeze_support
from pathlib import Path
import sys

from av import FFmpegError
import cv2

from sport_vision.application.jump_rope import CALIBRATION_MS, analyze_video
from sport_vision.application.jump_rope_live import run_live
from sport_vision.cli.jump_rope_preview import JumpRopePreview
from sport_vision.common.local_artifacts import atomic_text_output
from sport_vision.common.paths import DEFAULT_MODEL, JUMP_ROPE_DIR
from sport_vision.common.ui_text import ChineseArgumentParser, status_name


def main(argv=None) -> int:
    parser = ChineseArgumentParser(description="单人双脚单摇跳绳，支持摄像头现场测试和录像分析。")
    parser.add_argument("video", type=Path, nargs="?", metavar="录像", help="离线分析的原始录像")
    parser.add_argument("--camera", type=int, metavar="编号", help="电脑摄像头编号，默认 0")
    parser.add_argument(
        "--no-preview", action="store_true", help="现场测试仅用终端，站姿确认后自动开始"
    )
    parser.add_argument(
        "--save-dir", type=Path, metavar="目录", help="现场录像保存目录，默认 output/jump-rope"
    )
    parser.add_argument(
        "--facing",
        required=True,
        choices=("left", "right"),
        metavar="方向",
        help="人面朝画面的方向。left 向左，right 向右",
    )
    parser.add_argument("--start", type=float, metavar="秒", help="开测在录像中的时间，默认 1 秒")
    parser.add_argument(
        "--duration", type=float, default=60.0, metavar="秒", help="计分时长，默认 60 秒"
    )
    parser.add_argument(
        "--rope-hue",
        type=int,
        default=60,
        metavar="色相",
        help="高饱和度绳体的 OpenCV 色相，0 至 179，默认绿色 60",
    )
    parser.add_argument(
        "--model", type=Path, default=DEFAULT_MODEL, metavar="模型", help="人体模型路径"
    )
    parser.add_argument("--report", type=Path, metavar="新文件", help="另存逐次分析记录为 JSON")
    args = parser.parse_args(argv)
    if args.video is None:
        if args.camera is None:
            args.camera = 0
        if args.camera < 0:
            parser.error("电脑摄像头编号必须大于或等于零。")
        if args.start is not None:
            parser.error("摄像头模式在站姿确认并倒数后开测。")
    elif args.camera is not None or args.save_dir is not None or args.no_preview:
        parser.error("使用录像分析时，请省略现场摄像头、预览和录像目录选项。")
    start_ms = (1.0 if args.start is None else args.start) * 1000
    if not isfinite(start_ms):
        parser.error("请填写有效的录像开测时间。")
    if start_ms < CALIBRATION_MS:
        parser.error("录像开测时间至少为一秒，请预留站姿校准。")
    if not isfinite(args.duration) or not 0.001 <= args.duration <= 60:
        parser.error("计分时长必须大于零且不超过 60 秒。")
    if not 0 <= args.rope_hue <= 179:
        parser.error("绳体色相必须在 0 至 179 之间。")
    if args.report and (args.report.exists() or args.report.is_symlink()):
        parser.error("报告文件已存在，请使用新文件名。")

    try:
        if args.camera is not None:
            return _run_camera(args)
        analysis = analyze_video(
            args.video,
            args.model,
            start_video_ms=round(start_ms),
            duration_ms=round(args.duration * 1000),
            facing=args.facing,
            rope_hue=args.rope_hue,
        )
        if args.report:
            with atomic_text_output(args.report, encoding="utf-8") as stream:
                report = {"video": str(args.video.resolve()), **asdict(analysis)}
                json.dump(report, stream, ensure_ascii=False, indent=2)
                stream.write("\n")
    except ValueError as error:
        print(f"试测失败：{error}", file=sys.stderr)
        return 1
    except FileExistsError:
        print("报告文件已存在，请使用新文件名。", file=sys.stderr)
        return 1
    except (OSError, FFmpegError, cv2.error, RuntimeError, OverflowError):
        print("试测失败，请检查录像、人体模型和报告目录。", file=sys.stderr)
        return 1

    result = analysis.result
    print(
        f"确认过绳 {result.count} 次，观察到完整起落 {result.candidate_count} 次，"
        f"待复核动作 {result.review_count} 次。"
    )
    event_reasons = {event.reason for event in result.events if event.status == "review"}
    for reason in result.review_reasons:
        if reason not in event_reasons:
            print(f"{status_name('review')}：{reason}。")
    for event in result.events:
        if event.status == "review":
            video_seconds = (analysis.start_video_ms + event.takeoff_ms) / 1000
            print(f"录像 {video_seconds:.3f} 秒附近：{event.reason}。")
    if args.report:
        print(f"报告已保存至 {args.report}")
    return 0


def _run_camera(args) -> int:
    preview = None if args.no_preview else JumpRopePreview()
    logger = logging.getLogger("sport_vision.client")
    handler = logging.NullHandler()
    logger.addHandler(handler)
    try:
        return _run_camera_with_preview(args, preview)
    finally:
        logger.removeHandler(handler)
        if preview is not None:
            preview.close()


def _run_camera_with_preview(args, preview) -> int:
    final = run_live(
        args.camera,
        args.model,
        args.save_dir or JUMP_ROPE_DIR,
        duration_ms=round(args.duration * 1000),
        facing=args.facing,
        rope_hue=args.rope_hue,
        notify=lambda message: print(message, flush=True),
        preview=preview,
    )
    if final is None:
        print("已取消，尚未开测。")
        return 0
    print(
        f"{status_name(final.status)}。用时 {final.duration_ms / 1000:.1f} 秒，"
        f"确认过绳 {final.result.count} 次，待复核动作 {final.result.review_count} 次。",
        flush=True,
    )
    for reason in final.result.review_reasons:
        print(f"{status_name('review')}：{reason}。")
    if args.report:
        payload = asdict(final)
        payload["video"] = str(final.video.resolve()) if final.video is not None else None
        with atomic_text_output(args.report, encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        print(f"报告已保存至 {args.report}")
    if preview is not None:
        try:
            preview.show_result(final.result.count, final.video is not None)
        except KeyboardInterrupt:
            pass
    if final.video is None:
        print("本轮录像保存失败，请检查摄像头和保存目录。", file=sys.stderr)
        return 1
    return int(final.status == "equipment_interrupted")


if __name__ == "__main__":
    freeze_support()
    raise SystemExit(main())
