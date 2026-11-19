"""标记横杠后，进行正面拍摄的引体向上自动测试。"""

from sport_vision.common.ui_text import ChineseArgumentParser, status_name
from contextlib import ExitStack
from math import isfinite
from pathlib import Path
import sys
from time import monotonic

import cv2
import numpy as np

from sport_vision.camera.camera_feed import CameraFeed
from sport_vision.camera.camera_frames import received_time, stream_identity
from sport_vision.camera.camera_source import SOURCE_HELP, parse_camera_source
from sport_vision.vision.pose_worker import PoseWorkerError
from sport_vision.vision.pullup_bar import select_bar
from sport_vision.exercises.pullup_session import PullUpSession
from sport_vision.vision.pullup_vision import BarLine, PullUpVision
from sport_vision.vision.pullup_worker import PullUpSnapshot, QueuedPullUpVision
from sport_vision.common.paths import DEFAULT_MODEL
from sport_vision.common.overlay import draw_overlay
from sport_vision.cli.preview import open_preview
from sport_vision.media.stream_recording import camera_recording as AttemptVideo
from sport_vision.media.situp_recording import AttemptVideo as FileRecording
from sport_vision.speech.situp_speech import CameraSpeech, TestSpeech as PullUpSpeech

from sport_vision.common.paths import ROOT
from sport_vision.common.paths import DEFAULT_FACE_MODEL

WINDOW = "引体向上测试"


def overlay(frame, vision, session, now):
    line = vision.bar.line
    region = getattr(vision.bar, "region", None)
    if region:
        left, top, right, bottom = map(round, region)
        cv2.rectangle(frame, (left, top), (right, bottom), (100, 220, 170), 2)
    if line:
        cv2.line(
            frame,
            (round(line.x1), round(line.y1)),
            (round(line.x2), round(line.y2)),
            (255, 180, 0),
            3,
        )
    if vision.chin:
        cv2.circle(frame, tuple(round(v) for v in vision.chin), 5, (0, 180, 255), -1)
    if session.phase == "finished":
        score = (
            "未开测，无成绩"
            if session.started_at is None
            else f"引体向上：{session.count}次 | 用时：{session.elapsed(now):.1f}秒"
        )
        lines = [
            "测试结果",
            score,
            f"结束原因：{status_name(session.reason)} | {'需要复核' if session.reviews else '已确认'}",
            "；".join(map(status_name, session.reviews)),
            "空格键：重置 | B：标记横杠 | Q / Esc：退出",
        ]
    else:
        lines = [
            f"{status_name(session.phase)} | 引体向上：{session.count}次 | 用时：{session.elapsed(now):.1f}秒",
            session.counter.phase
            if session.phase == "running"
            else "举手 → 上杠 → 悬垂 → 预备 → 开始",
            session.feedback,
            "B：测试前标记横杠 | Q：结束测试 | Esc：退出",
        ]
        if session.reviews:
            lines.append("需要复核：" + "；".join(map(status_name, session.reviews)))
    if getattr(vision.bar, "failed", False):
        lines.insert(0, "横杠校准失效，请按 B 重新标记")
    draw_overlay(frame, vision.landmarks, lines)


def _set_calibration(vision, line, frame, region):
    if region is None:
        vision.set_bar(line, frame)
    else:
        vision.set_bar(line, frame, region=region)


def _run_camera(args):
    """Preview and record every available frame; score only completed jobs."""
    session = PullUpSession()
    frame = np.zeros((720, 960, 3), dtype=np.uint8)
    directory = ROOT / "output" / "pullups" if args.record else None
    last_sample = result_sample = None
    last_timestamp = -1
    generation = session.generation
    bar_ready = window_open = False
    region = getattr(args, "test_region", None)
    now = 0.0
    with ExitStack() as stack:
        source = stack.enter_context(CameraFeed(args.camera, retry=True))
        recording = AttemptVideo(directory, source=args.camera, camera=source)
        raw_stream = getattr(recording, "raw_stream", False) is True
        vision = stack.enter_context(
            QueuedPullUpVision(
                args.model,
                args.face_model,
                session.config,
                prefer_gpu=False if region is None else None,
            )
        )
        speaker = stack.enter_context(CameraSpeech()) if not args.silent else None
        speech = PullUpSpeech(speaker) if speaker else None
        origin = monotonic()

        def events(sample=None, *, frame_result=False):
            for kind, text in session.drain_events():
                if text and kind != "cancel_prepare":
                    print(f"{now:.3f}秒 | {status_name(kind)} | {text}", flush=True)
                if speech:
                    speech.event(kind, text)
            if speech:
                speech.poll()
            if sample is not None and raw_stream:
                recording.note(
                    sample[0],
                    [session.feedback],
                    frame=sample,
                    count=session.count,
                    phase=session.phase,
                    reason=session.reason,
                    final=session.phase == "finished" and not frame_result,
                    inference_skipped=vision.stats["skipped"],
                )

        def finish(reason, sample=None):
            if session.phase != "finished":
                session.finish(now, reason)
                events(sample)
            recording.finish()

        def captured_during_test(sample):
            return (
                session.phase == "running"
                and min(sample[0], received_time(sample, origin)) >= origin + session.started_at
            )

        try:
            open_preview(WINDOW, frame)
            window_open = True
            while True:
                now = monotonic() - origin
                redraw = False
                latest = source.latest
                fresh = latest is not None and (
                    last_sample is None
                    or (
                        latest[0] != last_sample[0]
                        or stream_identity(latest) != stream_identity(last_sample)
                    )
                )
                if fresh:
                    if last_sample is not None and (
                        stream_identity(latest) != stream_identity(last_sample)
                        or latest[1].shape[:2] != last_sample[1].shape[:2]
                    ):
                        vision.invalidate("摄像头连接或分辨率已改变，请重新核对校准")
                        session.review("摄像头连接或分辨率已改变")
                        finish("equipment_interrupted", last_sample)
                    last_sample = latest
                    redraw = True
                timeout = monotonic() - received_time(latest, origin)
                if source.error or timeout > (5.0 if last_sample is None else 1.0):
                    if session.phase != "finished":
                        vision.invalidate(source.error or "摄像头画面读取超时")
                        session.review(source.error or "摄像头画面读取超时")
                        finish("equipment_interrupted", last_sample)
                        redraw = True
                    fresh = False

                result = vision.take_result()
                if result is not None:
                    try:
                        result.raise_for_error()
                    except PoseWorkerError as error:
                        vision.invalidate(str(error))
                        session.review(str(error))
                        finish("equipment_interrupted", result.metadata)
                    else:
                        received_at = received_time(result.metadata, origin)
                        result_age = monotonic() - received_at
                        if result_age > 1.0:
                            result_sample = None
                            if session.phase == "running":
                                issue = "识别结果延迟过大，请检查设备负载后重测"
                                vision.invalidate(issue)
                                session.review(issue)
                                finish("equipment_interrupted", result.metadata)
                            elif session.phase != "finished":
                                session.interrupt_preparation()
                                session.feedback = "正在等待新的识别画面，请稍候"
                        elif session.started_at is not None and min(
                            result.metadata[0], received_at
                        ) < (origin + session.started_at):
                            result_sample = None
                        else:
                            result_sample = result.metadata
                            now = monotonic() - origin
                            session.update(
                                result.poses.observation,
                                result_sample[0] - origin,
                                auto_reset=(
                                    not vision.bar.failed and not (speech and speech.result_pending)
                                ),
                                cue_now=now,
                            )
                            events(result_sample, frame_result=True)
                            if session.phase == "finished":
                                recording.finish()
                            if generation != session.generation:
                                generation = session.generation
                                vision.reset()
                                result_sample = None
                                if speech:
                                    speech.cancel_preparation()
                    redraw = True

                now = monotonic() - origin
                previous_phase = session.phase
                started = session.advance_preparation(
                    now, speech_pending=bool(speech and speech.pullup_prepare_pending)
                )
                events()
                redraw |= session.phase != previous_phase
                if started and raw_stream:
                    recording.start(origin + session.started_at, "pullups")
                    recording.note(
                        origin + session.started_at,
                        ["开始"],
                        count=session.count,
                        phase=session.phase,
                    )

                if fresh:
                    raw = last_sample[1]
                    captured_at = last_sample[0] - origin
                    if not bar_ready:
                        coordinates = getattr(args, "bar_line", None)
                        line = (
                            BarLine(*coordinates).validate(raw)
                            if coordinates is not None
                            else select_bar(raw)
                        )
                        if line is None:
                            finish("manual", last_sample)
                            break
                        _set_calibration(vision, line, raw, region)
                        bar_ready = True
                    timestamp = max(last_timestamp + 1, round(captured_at * 1000))
                    last_timestamp = timestamp
                    vision.submit(
                        raw,
                        timestamp,
                        captured_at,
                        running=captured_during_test(last_sample),
                        metadata=last_sample,
                    )

                if redraw and last_sample is not None:
                    frame = last_sample[1].copy()
                    # Never paint landmarks from an older result onto a new frame.
                    visible_vision = (
                        vision if result_sample is last_sample else PullUpSnapshot(vision.bar)
                    )
                    overlay(frame, visible_vision, session, now)
                    if fresh and captured_during_test(last_sample):
                        recording.set_fps(source.fps)
                        recording.write(frame, last_sample[0], "pullups")
                cv2.imshow(WINDOW, frame)
                key = cv2.waitKey(10) & 0xFF
                closed = cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
                now = monotonic() - origin
                if key == 27 or closed:
                    if session.phase == "running" and vision.pending_before(last_timestamp):
                        session.review("退出时仍有待识别画面，请结合原始录像复核")
                    vision.reset()
                    finish("manual", last_sample)
                    break
                if key in (ord("q"), ord("Q")):
                    if session.phase == "finished":
                        break
                    if session.phase == "running" and vision.pending_before(last_timestamp):
                        session.review("手动结束时仍有待识别画面，已保留确认次数")
                    vision.reset()
                    result_sample = None
                    finish("manual", last_sample)
                    if last_sample is not None:
                        frame = last_sample[1].copy()
                        overlay(frame, PullUpSnapshot(vision.bar), session, now)
                if key in (ord("b"), ord("B")) and last_sample is not None:
                    if session.phase == "running":
                        session.feedback = "测试期间横杠标线已锁定，请先结束本轮再调整"
                    elif not (speech and speech.result_pending):
                        line = select_bar(
                            last_sample[1], vision.bar.line if not vision.bar.failed else None
                        )
                        if line is not None:
                            _set_calibration(vision, line, last_sample[1], region)
                            if speech:
                                speech.cancel_preparation()
                            session.reset()
                            generation = session.generation
                            result_sample = None
                            bar_ready = True
                if (
                    key == ord(" ")
                    and session.phase == "finished"
                    and not vision.bar.failed
                    and not (speech and speech.result_pending)
                ):
                    session.reset()
                    vision.reset()
                    generation = session.generation
                    result_sample = None
        except (OSError, RuntimeError, ValueError, cv2.error) as error:
            session.review(str(error))
            finish("equipment_interrupted", last_sample)
            raise
        finally:
            recording.finish()
            if window_open:
                cv2.destroyAllWindows()
            if speech:
                speech.wait()
            score = (
                "未开测，无成绩" if session.started_at is None else f"{session.count} 次引体向上"
            )
            print(
                f"测试结果 | {score} | {session.elapsed(now):.1f}秒 | {status_name(session.reason or session.phase)}"
                f" | 复核说明：{'；'.join(map(status_name, session.reviews)) or '无'}",
                flush=True,
            )


def run(args):
    if args.camera is not None:
        return _run_camera(args)
    session = PullUpSession()
    recording_directory = ROOT / "output" / "pullups" if args.record else None
    recording = FileRecording(recording_directory)
    writer = None
    frame = np.zeros((720, 960, 3), dtype=np.uint8)
    now = 0.0
    last_timestamp = -1
    frame_number = 0
    raw_frame = None
    bar_ready = False
    region = getattr(args, "test_region", None)
    generation = session.generation
    window_open = False
    with ExitStack() as stack:
        vision = stack.enter_context(
            PullUpVision(
                args.model,
                args.face_model,
                session.config,
                prefer_gpu=False if region is None else None,
            )
        )
        capture = cv2.VideoCapture(str(args.video))
        stack.callback(capture.release)
        if not capture.isOpened():
            raise ValueError(f"无法打开视频：{args.video}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not isfinite(fps) or fps <= 0:
            raise ValueError("无法获取视频帧率，请重新导出为 MP4")

        def events():
            for kind, text in session.drain_events():
                if text and kind != "cancel_prepare":
                    print(f"{now:.3f}秒 | {status_name(kind)} | {text}", flush=True)

        try:
            if args.preview:
                open_preview(WINDOW, frame)
                window_open = True
            while True:
                loop_started = monotonic()
                ok, raw = capture.read()
                if not ok:
                    if session.phase != "finished":
                        session.finish(now, "video_truncated")
                        events()
                    break
                frame = raw.copy()
                now = frame_number / fps
                frame_number += 1
                if ok:
                    raw_frame = raw.copy()
                    if not bar_ready:
                        coordinates = getattr(args, "bar_line", None)
                        if coordinates is not None:
                            line = BarLine(*coordinates).validate(raw_frame)
                        elif args.preview:
                            line = select_bar(raw_frame)
                        else:
                            raise ValueError("使用 --no-preview 时必须提供 --bar-line X1 Y1 X2 Y2")
                        if line is None:
                            session.finish(now, "manual")
                            events()
                            break
                        _set_calibration(vision, line, raw_frame, region)
                        bar_ready = True
                    timestamp = max(last_timestamp + 1, round(now * 1000))
                    last_timestamp = timestamp
                    observation = vision.observe(
                        frame, timestamp, now, running=session.phase == "running"
                    )
                    session.update(observation, now, auto_reset=False)
                    session.advance_preparation(now)
                    events()
                    if generation != session.generation:
                        generation = session.generation
                        vision.reset()
                    overlay(frame, vision, session, now)
                    if session.phase == "running":
                        recording.write(frame, now, "pullups")
                    elif session.phase == "finished":
                        recording.finish()
                    if args.output:
                        if writer is None:
                            args.output.parent.mkdir(parents=True, exist_ok=True)
                            # Exclusive reservation prevents accidental overwrite, including races.
                            with args.output.open("xb"):
                                pass
                            h, w = frame.shape[:2]
                            writer = cv2.VideoWriter(
                                str(args.output),
                                cv2.VideoWriter_fourcc(*"mp4v"),
                                fps,
                                (w - w % 2, h - h % 2),
                            )
                            if not writer.isOpened():
                                raise ValueError("无法打开输出 MP4 编码器")
                        h, w = frame.shape[:2]
                        writer.write(frame[: h - h % 2, : w - w % 2])
                if args.preview:
                    cv2.imshow(WINDOW, frame)
                    delay = max(1, round((1 / fps - (monotonic() - loop_started)) * 1000))
                    key = cv2.waitKey(delay) & 0xFF
                    closed = cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
                    if key == 27 or closed:
                        if session.phase != "finished":
                            session.finish(now, "manual")
                            events()
                        break
                    if key in (ord("q"), ord("Q")):
                        if session.phase == "finished":
                            break
                        session.finish(now, "manual")
                        recording.finish()
                        events()
                        overlay(frame, vision, session, now)
                        break
                    if key in (ord("b"), ord("B")) and raw_frame is not None:
                        if session.phase == "running":
                            session.feedback = "测试期间横杠标线已锁定，请先结束本轮再调整"
                        else:
                            line = select_bar(
                                raw_frame, vision.bar.line if not vision.bar.failed else None
                            )
                            if line is not None:
                                _set_calibration(vision, line, raw_frame, region)
                                session.reset()
                                generation = session.generation
                # Video output is one attempt; never start a second person in the same file.
                if session.phase == "finished":
                    break
        except (OSError, RuntimeError, ValueError, cv2.error) as error:
            if session.phase != "finished":
                session.review(str(error))
                session.finish(now, "equipment_interrupted")
                events()
            raise
        finally:
            recording.finish()
            if writer is not None:
                writer.release()
            if window_open:
                cv2.destroyAllWindows()
            score = (
                "未开测，无成绩" if session.started_at is None else f"{session.count} 次引体向上"
            )
            print(
                f"测试结果 | {score} | {session.elapsed(now):.1f}秒 | {status_name(session.reason or session.phase)}"
                f" | 复核说明：{'；'.join(map(status_name, session.reviews)) or '无'}",
                flush=True,
            )


def parse_args(argv=None):
    parser = ChineseArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, nargs="?")
    parser.add_argument("--camera", type=parse_camera_source, nargs="?", const=0, help=SOURCE_HELP)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--face-model", type=Path, default=DEFAULT_FACE_MODEL)
    parser.add_argument(
        "--bar-line",
        type=float,
        nargs=4,
        metavar=("X1", "Y1", "X2", "Y2"),
        help="教师标记的横杠上沿坐标（原图像素）；未指定时在画面上选择",
    )
    parser.add_argument(
        "--test-region",
        type=float,
        nargs=4,
        metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
        help="测试区左上角和右下角坐标（原图像素）",
    )
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--no-preview", dest="preview", action="store_false")
    parser.add_argument("--silent", action="store_true")
    args = parser.parse_args(argv)
    if (args.video is None) == (args.camera is None):
        parser.error("请选择视频文件或使用 --camera")
    if args.camera is not None and (args.output or not args.preview):
        parser.error("摄像头模式需要预览窗口，且不能使用 --output")
    if not args.preview and args.bar_line is None:
        parser.error("使用 --no-preview 时必须提供 --bar-line X1 Y1 X2 Y2")
    if args.bar_line is not None and not all(isfinite(value) for value in args.bar_line):
        parser.error("--bar-line 坐标必须为有限数值")
    if args.test_region is not None and not all(isfinite(value) for value in args.test_region):
        parser.error("--test-region 坐标必须为有限数值")
    if args.record and args.camera is None:
        parser.error("--record 仅用于摄像头模式；处理视频请使用 --output")
    if args.output and (args.output.suffix.lower() != ".mp4" or args.output.exists()):
        parser.error("--output 必须是尚不存在的 .mp4 文件")
    if args.video and not args.video.is_file():
        parser.error(f"未找到视频：{args.video}")
    for model in (args.model, args.face_model):
        if not model.is_file():
            parser.error(f"未找到模型：{model}，请参阅 README 中的安装说明。")
    return args


def main():
    try:
        run(parse_args())
    except (OSError, RuntimeError, ValueError, cv2.error) as error:
        print(f"错误：{error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
