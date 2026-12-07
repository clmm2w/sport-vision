"""立定跳远的离线关键帧、落地点建议和手点复核。"""

from math import isfinite
from pathlib import Path
import sys

import av
import cv2

from sport_vision.application.long_jump_review import (
    REVIEW_DIRECTORY,
    build_jump_review,
    load_jump_review,
    manual_review,
    mark_contact,
    review_status,
    save_frame,
)
from sport_vision.application.long_jump_setup import JumpSetup, load_jump_setup, save_jump_setup
from sport_vision.cli.preview import select_video_points
from sport_vision.common.paths import DEFAULT_MODEL
from sport_vision.common.ui_text import ChineseArgumentParser, status_name
from sport_vision.media.playback import VideoPlayback
from sport_vision.vision.long_jump_calibration import (
    MatCalibration,
    MatScaleLine,
    SegmentedMatCalibration,
)


WINDOW = "立定跳远录像试测"


def _choose_video() -> Path | None:
    try:
        from tkinter import Tk, TclError, filedialog
    except ImportError as error:
        raise ValueError("无法打开文件选择器，请在命令行提供录像路径。") from error
    try:
        root = Tk()
        try:
            root.withdraw()
            selected = filedialog.askopenfilename(
                parent=root,
                title="选择跳远录像",
                filetypes=[("录像文件", "*.mp4 *.mov *.mkv *.avi"), ("所有文件", "*")],
            )
        finally:
            root.destroy()
    except TclError as error:
        raise ValueError("无法打开文件选择器，请在命令行提供录像路径。") from error
    return Path(selected) if selected else None


def _select_calibration(player, frame, start_cm, end_cm):
    start, end = f"{start_cm:g} 厘米线", f"{end_cm:g} 厘米线"
    prompts = (
        f"点击 {start}远离镜头的一端" + ("，尽量用空垫画面" if start_cm == 0 else ""),
        f"点击 {start}靠近镜头的一端",
        f"点击 {end}靠近镜头的一端，对齐同侧起点",
        f"点击 {end}远离镜头的一端，对齐同侧起点",
    )
    while (selection := select_video_points(WINDOW, player, frame, prompts)) is not None:
        frame, points = selection
        try:
            return frame, MatCalibration(points, end_cm, start_cm=start_cm)
        except ValueError as error:
            print(f"{error} 请重新选择四个点。", flush=True)
    return None


def _select_scale(player, frame, marks):
    prompts = tuple(
        f"点击 {cm:g} 厘米线{side}的一端" for cm in marks for side in ("远离镜头", "靠近镜头")
    )
    while (selection := select_video_points(WINDOW, player, frame, prompts)) is not None:
        frame, points = selection
        try:
            return SegmentedMatCalibration(
                [
                    MatScaleLine(cm, far, near)
                    for cm, far, near in zip(marks, points[::2], points[1::2])
                ]
            )
        except ValueError as error:
            print(f"{error} 请重新选择所用刻度。", flush=True)
    return None


def _verify_calibration(player, frame, setup):
    while True:
        status = setup.alignment(frame[1])
        if status == "aligned":
            print("画面对齐，已复用垫面标定。", flush=True)
            return frame
        if status == "size_changed":
            raise ValueError("录像尺寸有变化，请重新标定。")
        prompt = (
            "垫面位置有变化。请选择空垫画面后按回车复查，或按 Esc 退出后重标。"
            if status == "moved"
            else "画面无法确认对齐。请选择空垫画面后按回车复查，或按 Esc 退出。"
        )
        selection = select_video_points(WINDOW, player, frame, (), confirmation=prompt)
        if selection is None:
            return None
        frame, _ = selection


def _measure_attempt(player, review, item):
    frame = player.seek(item.review_time)
    suggestion = item.suggestion
    message = f"第 {item.index} 跳。逐帧核对两脚、落地后滑动和撑地，再点选计分触地点。"
    while (
        selection := select_video_points(
            WINDOW, player, frame, (message,), suggestion=suggestion, allow_skip=True
        )
    ) is not None:
        if selection == "skip":
            print(f"第 {item.index} 跳{status_name('review')}。", flush=True)
            return True
        frame, points = selection
        point = points[0]
        try:
            distance = manual_review(review, item, frame[0], point)
        except ValueError as error:
            if review_status(review, item) == "confirmed":
                return True
            message = f"{error} 请重新选点，或按 S 跳过。"
            suggestion = None
            continue
        result = f"手点测距 {distance:.1f} 厘米"
        path = review.directory / f"{item.index:02d}-manual-distance.png"
        try:
            save_frame(path, mark_contact(frame[1], point, result, (0, 225, 255)))
        except (OSError, ValueError, cv2.error):
            print("手点已保存，未能另存标注图。", flush=True)
        print(f"{result}，选点时刻 {frame[0]:.3f} 秒。", flush=True)
        return True
    return False


def _review_attempts(player, review):
    for item in review.items:
        status = status_name(review_status(review, item))
        print(f"第 {item.index} 跳，起跳 {item.takeoff_time:.3f} 秒，{status}。", flush=True)
    print(f"复核记录已保存到 {review.directory}", flush=True)
    for item in review.items:
        if item.evidence == "calibration_changed":
            print(f"第 {item.index} 跳垫面位置有变化，请重新标定。", flush=True)
            continue
        if review_status(review, item) == "review" and not _measure_attempt(player, review, item):
            break


def run(args):
    if args.review_dir:
        review = load_jump_review(args.review_dir)
        with VideoPlayback(review.video) as player:
            _review_attempts(player, review)
        return
    with VideoPlayback(args.video) as player:
        first = player.next_frame()
        if first is None:
            raise ValueError("录像中没有可解码的视频帧。")
        if args.calibration:
            setup = load_jump_setup(args.calibration)
            calibration_frame = _verify_calibration(player, first, setup)
            if calibration_frame is None:
                return
            calibration, measurement = setup.geometry, setup.measurement
        else:
            selection = _select_calibration(player, first, 0, args.reference_cm)
            if selection is None:
                return
            calibration_frame, calibration = selection
            measurement = calibration

        marks = args.segment or args.scale_marks
        if marks and marks[-1] > calibration.reference_cm:
            raise ValueError("测距刻度超出整块垫面的标定范围。")
        if args.segment:
            selection = _select_calibration(player, calibration_frame, *args.segment)
            if selection is None:
                return
            _, measurement = selection
        elif args.scale_marks:
            measurement = _select_scale(player, calibration_frame, args.scale_marks)
            if measurement is None:
                return
        if args.save_calibration:
            setup = JumpSetup.from_frame(
                calibration_frame[1], calibration, measurement, reference_time=calibration_frame[0]
            )
            save_jump_setup(args.save_calibration, setup)
            print(f"标定已保存到 {args.save_calibration}", flush=True)

        print("正在分析录像中的起跳和落地动作。", flush=True)
        review = build_jump_review(
            args.video,
            player,
            calibration_frame[1],
            calibration,
            measurement,
            output=args.output,
            model=args.model,
        )
        if not review.items:
            print("没有找到可复核的跳跃候选，请检查起跳区标定和录像遮挡情况。")
            return
        _review_attempts(player, review)


def main(argv=None):
    parser = ChineseArgumentParser(description="立定跳远录像试测，提供鞋底选点建议和手点复核。")
    parser.add_argument(
        "video", type=Path, nargs="?", metavar="录像", help="海康原始录像路径，省略时打开文件选择器"
    )
    parser.add_argument(
        "--reference-cm", type=float, default=250, help="整块垫面标定的远端刻度，默认 250 厘米"
    )
    scale = parser.add_mutually_exclusive_group()
    scale.add_argument(
        "--segment",
        type=float,
        nargs=2,
        metavar=("起始刻度", "结束刻度"),
        help="鞋底候选和手点复核使用的局部刻度区间，例如 140 160，单位为厘米",
    )
    scale.add_argument(
        "--scale-marks",
        type=float,
        nargs="+",
        metavar="刻度",
        help="按从小到大选择多条实测厘米线，例如 50 100 150 200 250",
    )
    parser.add_argument("--calibration", type=Path, metavar="文件", help="复用已保存的垫面标定")
    parser.add_argument(
        "--save-calibration", type=Path, metavar="新文件", help="将本次标定保存为可复用文件"
    )
    parser.add_argument("--review-dir", type=Path, metavar="目录", help="继续已保存的逐跳复核")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="人体姿态模型路径")
    parser.add_argument(
        "--output", type=Path, default=REVIEW_DIRECTORY, help="逐跳复核记录保存目录"
    )
    args = parser.parse_args(argv)
    if args.review_dir and (args.video or args.calibration or args.save_calibration):
        parser.error("继续复核时，直接选择已有的复核记录目录。")
    if not isfinite(args.reference_cm) or args.reference_cm <= 0:
        parser.error("远端刻度必须大于 0。")
    marks = args.segment or args.scale_marks
    if marks and (
        len(marks) < 2
        or any(not isfinite(mark) or mark < 0 for mark in marks)
        or any(left >= right for left, right in zip(marks, marks[1:]))
        or (not args.calibration and marks[-1] > args.reference_cm)
    ):
        parser.error("请提供至少两个从小到大排列的刻度，且落在整块垫面的标定范围内。")
    try:
        if args.video is None and args.review_dir is None:
            args.video = _choose_video()
            if args.video is None:
                return 0
        run(args)
    except FileExistsError:
        print("试测失败：标定文件已存在，请使用一个新文件名。", file=sys.stderr)
        return 1
    except ValueError as error:
        print(f"试测失败：{error}", file=sys.stderr)
        return 1
    except (OSError, av.FFmpegError, cv2.error):
        print("处理录像失败，请检查原始文件、输出目录权限和显示环境。", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
