"""处理仰卧起坐录像，或使用摄像头进行限时测试。"""

import argparse
from sport_vision.common.ui_text import ChineseArgumentParser, status_name
from contextlib import nullcontext
from math import isfinite
from pathlib import Path
import os
import sys
from time import monotonic

import cv2
import numpy as np

from sport_vision.camera.camera_feed import CameraFeed
from sport_vision.camera.camera_frames import received_time, stream_identity
from sport_vision.camera.camera_source import CameraSource, SOURCE_HELP, parse_camera_source
from sport_vision.vision.pose_worker import (
    InferenceCancelled,
    QueuedPoseWorker as PoseWorker,
    PoseWorkerError,
)

from sport_vision.application.situp_camera import CameraAttempt
from sport_vision.exercises.situp_counter import SitUpCounter
from sport_vision.media.stream_recording import camera_recording as AttemptVideo
from sport_vision.media.live_preview import LivePreview, render_preview
from sport_vision.storage.situp_report import SitUpReport
from sport_vision.storage.situp_live_result import save_camera_result
from sport_vision.exercises.situp_session import SessionResult
from sport_vision.speech.situp_speech import CameraSpeech, TestSpeech, situp_result_announcement


from sport_vision.common.paths import DEFAULT_MODEL, ROOT
from sport_vision.common.overlay import draw_overlay
from sport_vision.cli.preview import open_preview, infer_live
from sport_vision.vision.pose import create_detector, detect_poses

WINDOW_NAME = "仰卧起坐录像（Q / Esc：退出）"
CAMERA_WINDOW = "仰卧起坐摄像头测试"


def process_video(args: argparse.Namespace) -> None:
    if not args.video.is_file():
        raise ValueError(f"未找到视频：{args.video}")
    if args.output:
        if args.output.suffix.lower() != ".mp4":
            raise ValueError("输出文件名必须以 .mp4 结尾。")
        if args.output.exists():
            raise ValueError(f"输出文件已存在: {args.output}，请使用新的文件名。")

    report_path = getattr(args, "report", None)
    if report_path and report_path.exists():
        raise ValueError(f"报告已存在：{report_path}，请使用新的文件名。")
    if report_path and report_path.resolve() in {
        args.video.resolve(),
        args.output.resolve() if args.output else None,
    }:
        raise ValueError("报告路径不能与输入或输出视频相同。")

    report = SitUpReport(str(args.video))
    capture = cv2.VideoCapture(str(args.video))
    writer = None
    output_reserved = False
    window_open = False
    try:
        if not capture.isOpened():
            raise ValueError(f"无法打开视频：{args.video}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not isfinite(fps) or fps <= 0:
            raise ValueError("无法获取视频帧率，请将视频重新导出为 MP4。")
        frame_duration_ms = max(1, round(1000 / fps))
        ok, frame = capture.read()
        if not ok:
            raise ValueError("无法解码任何视频画面。")

        counter = SitUpCounter()
        frames = 0
        last_timestamp_ms = -1
        count = 0
        ambiguous_frames = 0
        obscured_frames = 0
        stopped_early = False
        with create_detector(args.model, num_poses=2) as detector:
            if args.output:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                height, width = frame.shape[:2]
                descriptor = os.open(args.output, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                os.close(descriptor)
                output_reserved = True
                writer = cv2.VideoWriter(
                    str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
                )
                if not writer.isOpened():
                    raise ValueError(f"无法写入输出视频：{args.output}")
            if args.preview:
                open_preview(WINDOW_NAME, frame)
                window_open = True

            while ok:
                frame_started = monotonic()
                position_ms = capture.get(cv2.CAP_PROP_POS_MSEC)
                timestamp_ms = round(position_ms) if isfinite(position_ms) else -1
                if timestamp_ms <= last_timestamp_ms:
                    timestamp_ms = 0 if frames == 0 else last_timestamp_ms + frame_duration_ms
                last_timestamp_ms = timestamp_ms

                poses = detect_poses(detector, frame, timestamp_ms)
                multiple_people = len(poses) > 1
                landmarks = poses[0] if len(poses) == 1 else None
                result = counter.update(landmarks, timestamp_ms)
                report.observe(timestamp_ms, result, people=len(poses))
                if multiple_people:
                    ambiguous_frames += 1
                elif result.phase == "关键点不足，跟踪丢失":
                    obscured_frames += 1
                if result.count != count:
                    count = result.count
                    print(f"{timestamp_ms / 1000:7.2f}秒  仰卧起坐第 {count} 次", flush=True)
                frames += 1

                if args.preview or writer is not None:
                    feedback = "请仅保留运动员在画面内" if multiple_people else result.phase
                    lines = [f"仰卧起坐：{result.count}次    {timestamp_ms / 1000:.1f}秒", feedback]
                    if result.torso_angle is not None:
                        lines.append(f"躯干角度：{result.torso_angle:.0f}度")
                    if result.elbow_knee_ratio is not None:
                        lines.append(f"肘膝距离／躯干长度：{result.elbow_knee_ratio:.2f}")
                    draw_overlay(frame, landmarks, lines)
                if writer is not None:
                    writer.write(frame)
                if args.preview:
                    cv2.imshow(WINDOW_NAME, frame)
                    delay_ms = max(1, round(1000 * (1 / fps - (monotonic() - frame_started))))
                    key = cv2.waitKey(delay_ms) & 0xFF
                    if (
                        key in (ord("q"), 27)
                        or cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1
                    ):
                        stopped_early = True
                        break
                ok, frame = capture.read()
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if output_reserved and frames == 0:
            args.output.unlink(missing_ok=True)
        if window_open:
            cv2.destroyAllWindows()

    status = "提前结束" if stopped_early else "测试结束"
    print(f"{status} | 已处理 {frames} 帧 | 仰卧起坐总数：{count}次")
    if ambiguous_frames:
        print(f"需要复核 | 有 {ambiguous_frames} 帧检测到多人。")
    if obscured_frames:
        print(f"需要复核 | 有 {obscured_frames} 帧缺少必要的人体关键点。")
    gaps = report.to_dict()["summary"]["frame_gap_events"]
    if gaps:
        print(f"需要复核 | 有 {gaps} 次画面间隔过长，中断了待确认动作。")
    if report_path:
        report.save(report_path, stopped_early=stopped_early)
        print(f"复核报告：{report_path.resolve()}")
    if args.output:
        print(f"标注视频：{args.output}")


def camera_overlay(
    state: SessionResult, *, review_mode: bool = False, basic_mode: bool = False
) -> list[str]:
    if basic_mode and not review_mode:
        lines = camera_overlay(state)
        return [
            "基本起坐计数 | 全画面识别",
            "双手保持头侧，脚部落地",
            *[
                line.replace("已确认成绩：", "起坐次数：")
                .replace("请侧对摄像头躺稳", "请侧对摄像头做好准备")
                .replace("等待一名运动员躺稳", "等待一名运动员准备就位")
                for line in lines
            ],
        ]
    if review_mode:
        heading = "复核试测：仅记录观察到的动作数，不作为正式成绩"
        if state.phase == "running":
            return [
                heading,
                f"剩余：{state.remaining_seconds}秒 | 待复核动作数：{state.result.count}次",
                state.result.phase,
                "Q：结束测试",
            ]
        if state.phase == "finished":
            count = (
                f"待复核动作数：{state.result.count}次，需人工复核"
                if state.test_started
                else "未开测，未记录动作"
            )
            return [
                heading,
                count,
                f"结束原因：{status_name(state.end_reason)} | 用时：{state.elapsed_seconds:.1f}秒",
                "空格键：重新测试 | Q / Esc：退出",
            ]
        return [heading, *camera_overlay(state)]
    if state.phase == "idle":
        return ["摄像头全画面预览", "空格键：准备 | Q / Esc：退出"]
    if state.phase == "prep":
        return [f"准备：{state.remaining_seconds}秒", "请侧对摄像头躺稳", "Q：结束测试"]
    if state.phase == "waiting":
        return ["等待一名运动员躺稳", "请让肩、髋、膝清晰入镜；就位后自动开始", "Q：取消"]
    if state.phase == "finished":
        status = (
            "需要重测"
            if state.end_reason == "retake_required"
            else ("需要复核" if state.review_reasons else "测试结果")
        )
        score = (
            f"已确认成绩：{state.result.count}次仰卧起坐"
            if state.test_started
            else "未开测，无成绩"
        )
        return [
            status,
            score,
            f"结束原因：{status_name(state.end_reason)} | 用时：{state.elapsed_seconds:.1f}秒",
            *state.review_reasons,
            "空格键：重新测试 | Q / Esc：退出",
        ]
    minutes, seconds = divmod(state.remaining_seconds, 60)
    return [
        f"剩余：{minutes:02d}:{seconds:02d}    仰卧起坐：{state.result.count}次",
        state.result.phase,
        "Q：结束测试",
    ]


def process_camera(
    index: CameraSource,
    model: Path,
    record: bool = False,
    silent: bool = False,
    *,
    review_mode: bool = False,
    basic_mode: bool = True,
) -> None:
    recording_directory = ROOT / "output" / "recordings" if record else None
    recording = None
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    def make_attempt():
        height, width = frame.shape[:2]
        full_frame = (0, 0, width - 1, height - 1)
        return CameraAttempt(full_frame, full_frame, review_mode=review_mode, basic_mode=basic_mode)

    def overlay(state):
        return camera_overlay(state, review_mode=review_mode, basic_mode=basic_mode)

    session = make_attempt()
    clock_origin = monotonic()
    previous_state = session.snapshot(clock_origin)
    landmarks = None
    last_received = None
    last_timestamp_ms = -1
    window_open = False
    announced = False
    pending_keys = []
    journal_path = None
    journal_error = ""

    def announce_result(state, speech):
        nonlocal announced, journal_path, journal_error
        if state.phase != "finished" or announced:
            return
        announced = True
        count = state.result.count
        if getattr(recording, "raw_stream", False) is True:
            recording.note(
                monotonic(),
                overlay(state),
                count=count,
                phase=state.phase,
                end_reason=state.end_reason,
                final=True,
            )
        recording.finish()
        try:
            journal_path = save_camera_result(
                ROOT / "output" / "camera-results",
                state,
                feedback=session.feedback,
                review_mode=review_mode,
                basic_mode=basic_mode,
                video_path=recording.last_saved_path
                if isinstance(recording.last_saved_path, Path)
                else None,
                video_error=recording.error if isinstance(recording.error, str) else "",
            )
            journal_error = ""
            print(f"测试记录已保存：{journal_path.resolve()}", flush=True)
        except (OSError, ValueError) as error:
            journal_path = None
            journal_error = str(error)
            print(f"测试记录保存失败：{error}", file=sys.stderr, flush=True)
        if speech:
            if review_mode:
                cue = (
                    f"停止。试测观察到{count}次起坐动作，需人工复核，不作为正式成绩。"
                    if state.test_started
                    else "测试未开始，无动作记录。请检查就位提示。"
                )
            elif basic_mode:
                cue = (
                    f"停止，本轮记录{count}次起坐动作。"
                    if state.test_started
                    else "本轮未开测，未记录动作。"
                )
            else:
                cue = situp_result_announcement(
                    count, state.test_started, state.end_reason, review=bool(state.review_reasons)
                )
            speech.event("finish", cue)
        status = "需要复核" if state.review_reasons else "测试结束"
        if review_mode:
            score_text = (
                f"待复核动作数：{count}次，需人工复核"
                if state.test_started
                else "未开测，未记录动作"
            )
        elif basic_mode:
            score_text = f"起坐次数：{count}次" if state.test_started else "未开测，无成绩"
        else:
            score_text = (
                f"已确认成绩：{count}次仰卧起坐" if state.test_started else "未开测，无成绩"
            )
        print(f"{status} | {status_name(state.end_reason)} | {score_text}", flush=True)
        for reason in state.review_reasons:
            print(f"需要复核 | {reason}", flush=True)

    try:
        speech_context = nullcontext() if silent else CameraSpeech()
        with (
            CameraFeed(index, retry=True) as camera,
            PoseWorker(model, num_poses=4) as detector,
            speech_context as speech,
        ):
            recording = AttemptVideo(recording_directory, source=index, camera=camera)
            cues = TestSpeech(speech) if speech else None
            queued = callable(getattr(detector, "submit", None))
            last_packet = pose_packet = None
            stream_id = None
            display_signature = None
            _display_source = _display_pose = None

            def flush_inference():
                nonlocal landmarks, pose_packet
                if queued:
                    detector.flush()
                landmarks = pose_packet = None

            try:
                while True:
                    now = monotonic()
                    state = session.snapshot(now, finalize=False)
                    raw_recording = getattr(recording, "raw_stream", False) is True
                    if raw_recording and state.phase in ("prep", "waiting", "running"):
                        recording.start(now)
                    live = None
                    latest = camera.latest
                    latest_at = received_time(latest, last_received or clock_origin)
                    # Allow the device to open, then apply the same live-frame watchdog as a gym station.
                    timeout = 5.0 if last_received is None else (3.0 if basic_mode else 0.75)
                    fault = camera.error or (
                        "摄像头画面读取超时" if now - latest_at > timeout else ""
                    )
                    if queued:
                        current_stream = stream_identity(latest)
                        if current_stream is not None and current_stream != stream_id:
                            if stream_id is not None:
                                flush_inference()
                                last_packet = None
                                if state.phase in ("prep", "waiting", "running"):
                                    fault = "摄像头视频流已重新连接，请重新测试。"
                            stream_id = current_stream
                        # Score completed samples before submitting a newer one.
                        # A pre-deadline sample can finish after the clock reaches zero.
                        while state.phase != "finished" and not fault:
                            result = detector.take_result()
                            if result is None:
                                break
                            if result.generation != detector.stats["generation"]:
                                continue
                            try:
                                result.raise_for_error()
                            except PoseWorkerError as error:
                                fault = str(error)
                                break
                            packet = result.metadata
                            if stream_identity(packet) != current_stream:
                                continue
                            captured_at = packet[0]
                            if now - received_time(packet, captured_at) > 0.75:
                                if state.phase == "running" and not basic_mode:
                                    fault = "姿态识别过慢，请检查设备负载。"
                                else:
                                    session.feedback = "正在等待新的识别画面"
                                continue
                            if cues:
                                current = session.snapshot(now, finalize=False)
                                if current.phase in ("prep", "waiting"):
                                    cues.event("countdown", str(current.remaining_seconds))
                                session.start_allowed = not cues.preparation_pending
                            session.update(result.poses, captured_at, now)
                            landmarks, pose_packet = session.landmarks, packet
                            record_state = session.snapshot(now, finalize=False)
                            if (
                                raw_recording
                                and record
                                and state.phase in ("prep", "waiting", "running")
                            ):
                                recording.note(
                                    captured_at,
                                    overlay(record_state) + [session.feedback],
                                    frame=packet,
                                    count=record_state.result.count,
                                    phase=record_state.phase,
                                    inference_skipped=detector.stats["skipped"],
                                )
                            state = record_state
                        reached_deadline = session.deadline is not None and (
                            now >= session.deadline
                            or (latest is not None and latest[0] >= session.deadline)
                        )
                        if (
                            latest is not None
                            and latest is not last_packet
                            and not fault
                            and state.phase != "finished"
                        ):
                            last_packet = latest
                            captured_at, raw = latest
                            last_received = received_time(latest, captured_at)
                            resized = raw.shape != frame.shape
                            frame = raw
                            if resized:
                                flush_inference()
                                if state.phase in ("prep", "waiting", "running"):
                                    fault = "摄像头分辨率已改变，请重新开始测试。"
                                elif state.phase == "idle":
                                    session = make_attempt()
                            if not reached_deadline and not fault:
                                timestamp_ms = max(
                                    last_timestamp_ms + 1,
                                    round((captured_at - clock_origin) * 1000),
                                )
                                last_timestamp_ms = timestamp_ms
                                detector.submit(raw, timestamp_ms, metadata=latest)
                            if (
                                record
                                and not raw_recording
                                and state.phase in ("prep", "waiting", "running")
                                and (session.deadline is None or captured_at < session.deadline)
                            ):
                                recording.set_fps(getattr(camera, "fps", 50))
                                annotated = frame.copy()
                                draw_overlay(
                                    annotated,
                                    landmarks if pose_packet is latest else None,
                                    overlay(state) + [session.feedback],
                                )
                                recording.write(annotated, captured_at)
                        if reached_deadline and state.phase != "finished" and not fault:
                            if not detector.pending_before(last_timestamp_ms):
                                session.update([], session.deadline, now)
                            elif now > session.deadline + 0.75:
                                fault = "截止时间前的姿态识别未及时完成，请检查设备负载后重新测试。"
                    elif (
                        state.phase != "finished"
                        and not fault
                        and latest is not None
                        and latest[0] != last_received
                    ):
                        captured_at, raw = latest
                        last_received = captured_at
                        resized = raw.shape != frame.shape
                        frame = raw.copy()
                        timestamp_ms = max(
                            last_timestamp_ms + 1, round((captured_at - clock_origin) * 1000)
                        )
                        last_timestamp_ms = timestamp_ms
                        if session.deadline is not None and captured_at >= session.deadline:
                            session.update([], captured_at, now)
                            landmarks = None
                        else:
                            if resized:
                                if state.phase in ("prep", "waiting", "running"):
                                    session.review("摄像头分辨率已改变，请重新开始测试。")
                                    session.finish("equipment_interrupted", now)
                                if state.phase == "idle":
                                    session = make_attempt()
                            if not window_open:
                                open_preview(CAMERA_WINDOW, frame)
                                window_open = True
                                preview = frame.copy()
                                draw_overlay(
                                    preview, None, ["正在加载人体识别模型 | Q / Esc：退出"]
                                )
                                cv2.imshow(CAMERA_WINDOW, preview)
                            poses = None
                            live = LivePreview(
                                camera,
                                CAMERA_WINDOW,
                                captured_at,
                                frame.shape,
                                draw_overlay,
                                overlay(state) + [session.feedback],
                                recording=recording
                                if record and state.phase in ("prep", "waiting", "running")
                                else None,
                                deadline=session.deadline,
                            )
                            if hasattr(recording, "set_fps"):
                                recording.set_fps(getattr(camera, "fps", 50))
                            try:
                                poses = infer_live(
                                    detector,
                                    frame,
                                    timestamp_ms,
                                    CAMERA_WINDOW,
                                    pending_keys,
                                    refresh=live.poll,
                                )
                            except InferenceCancelled as stop:
                                pending_keys[:] = [stop.key]
                            except PoseWorkerError as error:
                                fault = str(error)
                            now = monotonic()
                            if (
                                poses is not None
                                and now - received_time(latest, captured_at) > 0.75
                            ):
                                poses = None
                                if state.phase == "running" and not basic_mode:
                                    fault = "姿态识别过慢，请检查设备负载。"
                                else:
                                    session.feedback = "正在等待新的识别画面"
                            if poses is not None:
                                if cues:
                                    current = session.snapshot(now, finalize=False)
                                    if current.phase in ("prep", "waiting"):
                                        cues.event("countdown", str(current.remaining_seconds))
                                    session.start_allowed = not cues.preparation_pending
                                session.update(poses, captured_at, now)
                                landmarks = session.landmarks
                            else:
                                landmarks = None
                        # Keep preparation and failed readiness checks, even when
                        # inference cannot return a pose. Idle previews stay private.
                        record_state = session.snapshot(now, finalize=False)
                        if (
                            record
                            and (
                                state.phase in ("prep", "waiting", "running")
                                or record_state.phase in ("prep", "waiting", "running")
                            )
                            and (session.deadline is None or captured_at < session.deadline)
                        ):
                            video_at, video_frame = (
                                live.frames[-1]
                                if live is not None and live.frames
                                else (captured_at, frame)
                            )
                            if session.deadline is None or video_at < session.deadline:
                                annotated = video_frame if raw_recording else video_frame.copy()
                                if not raw_recording:
                                    draw_overlay(
                                        annotated,
                                        landmarks if video_at == captured_at else None,
                                        overlay(record_state) + [session.feedback],
                                    )
                                recording.write(annotated, video_at)
                                if raw_recording:
                                    recording.note(
                                        captured_at,
                                        overlay(record_state) + [session.feedback],
                                        frame=latest,
                                        count=record_state.result.count,
                                        phase=record_state.phase,
                                    )
                    if fault and state.phase in ("prep", "waiting", "running"):
                        flush_inference()
                        session.review(fault)
                        session.finish("equipment_interrupted", now)
                    state = session.snapshot(now, finalize=False)
                    if cues:
                        if state.phase == "prep" and (
                            previous_state.phase != "prep"
                            or state.remaining_seconds != previous_state.remaining_seconds
                        ):
                            cues.event("countdown", str(state.remaining_seconds))
                        elif state.phase == "running" and previous_state.phase != "running":
                            cues.event(
                                "start",
                                "复核试测开始，动作次数需要人工确认。" if review_mode else "开始",
                            )
                        elif (
                            state.phase == "running"
                            and state.result.count > previous_state.result.count
                        ):
                            cues.event(
                                "count",
                                ("待复核，" if review_mode else "") + str(state.result.count),
                            )
                    if cues:
                        if basic_mode:
                            cues.observe_form(state.result, running=state.phase == "running")
                        cues.poll()
                    announce_result(state, cues)
                    previous_state = state
                    if state.phase == "finished":
                        recording.finish()
                    lines = overlay(state)
                    if session.feedback:
                        lines.append(session.feedback)
                    if state.phase == "finished":
                        if journal_path:
                            lines.append("测试记录已保存：" + journal_path.name)
                        elif journal_error:
                            lines.append("测试记录保存失败：" + journal_error)
                    if fault and state.phase == "idle":
                        lines.append(fault + " | 正在等待摄像头画面")
                    if state.review_reasons and state.phase == "running":
                        lines.append("需要复核: " + state.review_reasons[-1])
                    if record and state.phase != "finished":
                        lines.append(
                            "录像已开启，按空格准备后开始录制"
                            if state.phase == "idle"
                            else "正在录像：包含准备和等待就位画面"
                        )
                        if raw_recording:
                            lines.append("原始录像不叠字；成绩提示另存时间记录")
                    if record:
                        video_error = recording.error
                        if isinstance(video_error, str) and video_error:
                            lines.append("录像保存失败：" + video_error)
                        elif state.phase == "finished" and recording.last_saved_path is not None:
                            lines.append("录像已保存：" + recording.last_saved_path.name)
                        elif state.phase == "finished":
                            lines.append("未生成录像：本轮没有可录制的画面")
                    visible_landmarks = (
                        None
                        if state.phase == "finished" or (queued and pose_packet is not latest)
                        else landmarks
                    )
                    signature = (id(frame), state.phase, tuple(lines), id(visible_landmarks))
                    if not queued or signature != display_signature:
                        display = np.full_like(frame, 24) if state.phase == "finished" else frame
                        display = render_preview(display, draw_overlay, lines, visible_landmarks)
                        if live is not None and live.frames and state.phase != "finished":
                            display = live.display(lines)
                        if not window_open:
                            open_preview(CAMERA_WINDOW, display)
                            window_open = True
                        cv2.imshow(CAMERA_WINDOW, display)
                        display_signature = signature
                        # Keep identity references alive while the cache uses
                        # their ids, even if the capture replaces latest.
                        _display_source, _display_pose = frame, visible_landmarks
                    key = pending_keys.pop(0) if pending_keys else cv2.waitKey(1) & 0xFF
                    if key == 27 or cv2.getWindowProperty(CAMERA_WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                        flush_inference()
                        session.finish("early_stop", monotonic())
                        announce_result(session.snapshot(monotonic()), cues)
                        break
                    if key in (ord("q"), ord("Q")):
                        flush_inference()
                        if state.phase in ("idle", "finished"):
                            break
                        session.finish("early_stop", monotonic())
                    elif (
                        key == ord(" ")
                        and state.phase in ("idle", "finished")
                        and not fault
                        and latest is not None
                        and not (cues and cues.result_pending)
                    ):
                        recording.finish()
                        recording = AttemptVideo(recording_directory, source=index, camera=camera)
                        flush_inference()
                        last_packet = None
                        session = make_attempt()
                        if session.start(monotonic()):
                            if getattr(recording, "raw_stream", False) is True:
                                recording.start(monotonic())
                            if cues and session.snapshot(monotonic()).phase == "prep":
                                cues.event(
                                    "countdown",
                                    str(session.snapshot(monotonic()).remaining_seconds),
                                )
                            landmarks = None
                            announced = False
                            journal_path = None
                            journal_error = ""
            except (RuntimeError, ValueError, OSError, cv2.error) as error:
                session.review(str(error))
                session.finish("equipment_interrupted", monotonic())
                announce_result(session.snapshot(monotonic()), cues)
                raise
            finally:
                if announced and cues:
                    cues.wait()
    finally:
        if recording is not None:
            recording.finish()
        if window_open:
            cv2.destroyAllWindows()


def main() -> int:
    parser = ChineseArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, nargs="?", help="侧面拍摄的单人视频文件")
    parser.add_argument(
        "--camera",
        type=parse_camera_source,
        nargs="?",
        const=0,
        metavar="SOURCE",
        help=SOURCE_HELP + "（默认：0）",
    )
    parser.add_argument(
        "--model", type=Path, default=DEFAULT_MODEL, help="人体关键点模型 .task 文件路径"
    )
    parser.add_argument("--output", type=Path, help="将标注后的 MP4 保存为新文件")
    parser.add_argument("--report", type=Path, help="将视频计数时间和复核区间保存为新的 JSON 文件")
    parser.add_argument("--silent", action="store_true", help="关闭摄像头模式语音")
    parser.add_argument("--record", action="store_true", help="将每轮现场测试保存为本地 MP4 录像")
    parser.add_argument(
        "--review-mode",
        action="store_true",
        help="摄像头复核试测：在手部遮挡时观察身体动作，需人工复核，不作为正式成绩",
    )
    parser.add_argument("--no-preview", dest="preview", action="store_false", help="不打开预览窗口")
    args = parser.parse_args()
    if (args.video is None) == (args.camera is None):
        parser.error("请选择视频文件或使用 --camera，两者不能同时指定。")
    if args.report and args.camera is not None:
        parser.error("--report 仅用于输入视频；保存现场成绩请使用 gym_station.py。")
    if args.silent and args.camera is None:
        parser.error("--silent 需要配合 --camera 使用。")
    if args.record and args.camera is None:
        parser.error("--record 需要配合 --camera 使用；处理输入视频请使用 --output。")
    if args.review_mode and args.camera is None:
        parser.error("--review-mode 需要配合 --camera 使用。")
    if args.camera is not None and (args.output or not args.preview):
        parser.error("--camera 不能与 --output 或 --no-preview 同时使用。")
    try:
        if not args.model.is_file():
            raise ValueError(f"未找到模型：{args.model}，请参阅 README.md 中的下载命令。")
        if args.camera is not None:
            process_camera(
                args.camera, args.model, args.record, args.silent, review_mode=args.review_mode
            )
        else:
            process_video(args)
    except (ValueError, RuntimeError, OSError, cv2.error) as error:
        print(f"错误：{error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
