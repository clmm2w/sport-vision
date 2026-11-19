"""运行学校体育馆的单垫固定摄像头测试机位。"""

from sport_vision.common.ui_text import ChineseArgumentParser
from contextlib import contextmanager, nullcontext
from math import ceil
from pathlib import Path
import re
import sqlite3
import sys
from time import monotonic
from uuid import uuid4

import cv2
import numpy as np

from sport_vision.camera.camera_feed import CameraFeed, reserve_camera as reserve_device_camera
from sport_vision.camera.camera_frames import received_time, stream_identity
from sport_vision.camera.camera_source import CameraSource, SOURCE_HELP, parse_camera_source
from sport_vision.vision.gym_calibration import Calibration, calibrate, write_markers
from sport_vision.storage.gym_records import StationRecords, export_csv
from sport_vision.exercises.tracking import MAX_SAMPLE_GAP, TargetTracker
from sport_vision.common.paths import DEFAULT_MODEL
from sport_vision.common.overlay import draw_overlay
from sport_vision.cli.preview import infer_live, open_preview
from sport_vision.vision.pose_worker import (
    InferenceCancelled,
    QueuedPoseWorker as PoseWorker,
    PoseWorkerError,
)
from sport_vision.media.stream_recording import camera_recording as AttemptVideo
from sport_vision.media.live_preview import LivePreview, render_preview
from sport_vision.vision.situp_region import CameraRegion
from sport_vision.exercises.situp_session import SitUpSession
from sport_vision.speech.situp_speech import CameraSpeech, TestSpeech, situp_result_announcement


from sport_vision.common.paths import ROOT

TEST_SECONDS = 60
FRAME_TIMEOUT = 0.75
MARKER_GRACE = 0.5
READY_WAIT_SECONDS = 20
RESULT_SECONDS = 8
STATUS_LABELS = {
    "completed": "测试完成",
    "review": "需要复核",
    "retake": "需要重测",
    "early_stop": "提前结束",
    "equipment_interrupted": "设备中断",
    "storage_error": "成绩保存失败",
}
STATUS_SPEECH = {
    "review": "请老师复核。",
    "retake": "请重新测试。",
    "early_stop": "本轮提前结束。",
    "equipment_interrupted": "设备中断，请检查后重测。",
    "storage_error": "成绩保存失败，请老师记录屏幕次数，检查存储后重启机位。",
}


@contextmanager
def reserve_camera(data_dir: Path, index: CameraSource):
    # Retain the calibration API while sharing reservations with every runner.
    data_dir.mkdir(parents=True, exist_ok=True)
    with reserve_device_camera(index):
        yield


class GymAttempt:
    def __init__(self, calibration, records, speak, automatic: bool = False) -> None:
        self.tracker = TargetTracker(calibration.hip_zone, calibration.motion_zone)
        self.records = records
        self.speak = speak
        self.automatic = automatic
        self.session = SitUpSession(prep_seconds=0, test_seconds=TEST_SECONDS)
        self.student = ""
        self.prep_until = None
        self.started_at = None
        self.finished_at = None
        self.attempt_id = None
        self.status = ""
        self.reason = ""
        self.feedback = ""
        self.landmarks = None
        self.count = 0
        self.elapsed = 0.0
        self._spoken_second = 0
        self._checkpoint_second = 0
        self._review_reason = ""
        self._last_observed_at = None
        self.saved = False
        self.start_allowed = True

    def prepare(self, now: float, student_id: str | None = None) -> None:
        if self.status or self.attempt_id or self.prep_until is not None:
            return
        student = student_id or self.student
        if not student and self.automatic:
            student = f"guest-{uuid4().hex[:12]}"
        if not student:
            return
        self.student = student
        self.tracker.reset()
        self.prep_until = now + 5
        self._spoken_second = 5
        self.speak("5")

    def result_expired(self, now: float) -> bool:
        return (
            self.status != "storage_error"
            and self.automatic
            and self.finished_at is not None
            and now >= self.finished_at + RESULT_SECONDS
        )

    def observe(self, poses, captured_at: float, now: float, marker_issue: str) -> None:
        if self.status:
            return
        # A buffered frame captured during the countdown must never score.
        if self.started_at is not None and captured_at < self.started_at:
            return
        if self.started_at is not None and captured_at >= self.started_at + TEST_SECONDS:
            deadline = self.started_at + TEST_SECONDS
            if deadline - self._last_observed_at > MAX_SAMPLE_GAP:
                self._review_reason = self._review_reason or "临近截止时间时缺少摄像头画面。"
            self.complete(now)
            return

        target = None
        if marker_issue:
            if self.started_at is None:
                self.tracker.reset()
        else:
            target = self.tracker.observe(poses, captured_at)
        self.landmarks = target.landmarks if target else None
        self.feedback = marker_issue or (target.reason if target else "")

        if self.prep_until is not None:
            if now < self.prep_until:
                second = ceil(self.prep_until - now)
                if second != self._spoken_second:
                    self._spoken_second = second
                    self.speak(str(second))
                return
            if self.automatic and now >= self.prep_until + READY_WAIT_SECONDS:
                self.prep_until = None
                self.student = ""
                self.feedback = "就位检查超时，请按空格键重试。"
                self.speak(situp_result_announcement(0, False, "not_ready"))
                return
            if not self.start_allowed:
                return
            if not (
                now - captured_at <= 0.25
                and target
                and target.ready
                and target.landmarks
                and self.tracker.lock()
            ):
                self.feedback = self.feedback or "请躺稳，并让其他人离开测试区。"
                if self.automatic:
                    if self._spoken_second != 0:
                        self._spoken_second = 0
                        self.speak("请清空测试区。躺稳后自动开始。")
                    return
                self.prep_until = None
                self.speak("停止。测试未开始，无成绩。请调整姿势或清空测试区，然后重新开始。")
                return
            self.prep_until = None
            try:
                self.attempt_id = self.records.start(self.student)
            except (sqlite3.Error, OSError) as error:
                self.status = "storage_error"
                self.reason = f"无法建立测试成绩记录：{error}"
                self.finished_at = now
                self.speak("测试未开始，无成绩。" + STATUS_SPEECH["storage_error"])
                print(f"成绩保存失败 | {self.student} | {self.reason}", file=sys.stderr, flush=True)
                return
            self.session.start_ready(now, target.landmarks)
            self.started_at = now
            self._last_observed_at = captured_at
            self.speak("开始")
            return

        if self.started_at is None:
            return
        if target and target.retake:
            self.finish("retake", self.feedback, now)
            return
        result = self.session.update(self.landmarks, captured_at).result
        self._last_observed_at = captured_at
        if result.issue or self.landmarks is None:
            self._review_reason = (
                self._review_reason or result.issue or self.feedback or "姿态识别中断。"
            )
        self.feedback = self.feedback or result.phase
        self.elapsed = captured_at - self.started_at
        changed = result.count != self.count
        # Update the confirmed in-memory score before any fallible disk write.
        self.count = result.count
        if changed or int(self.elapsed) != self._checkpoint_second:
            try:
                self.records.checkpoint(self.attempt_id, self.count, self.elapsed)
            except (sqlite3.Error, OSError) as error:
                self.finish("equipment_interrupted", f"成绩中途保存失败：{error}", now)
                return
            self._checkpoint_second = int(self.elapsed)
        if changed and now < self.started_at + TEST_SECONDS:
            self.speak(str(self.count))

    def complete(self, now: float) -> None:
        status = "review" if self._review_reason else "completed"
        self.finish(status, self._review_reason, now)

    def finish(self, status: str, reason: str, now: float) -> None:
        if self.status or not (self.prep_until is not None or self.attempt_id is not None):
            return
        if self.started_at is not None:
            self.elapsed = min(TEST_SECONDS, max(0, now - self.started_at))
        # Never create a zero-score attempt just because preparation was cancelled.
        if self.attempt_id is not None:
            try:
                self.records.finish(self.attempt_id, self.count, self.elapsed, status, reason)
                self.saved = True
            except (sqlite3.Error, OSError) as error:
                status = "storage_error"
                reason = f"已确认 {self.count} 次；成绩保存失败：{error}。{reason}"
        self.status, self.reason = status, reason
        self.finished_at = now
        self.prep_until = None
        self.session.finish()
        self.speak(situp_result_announcement(self.count, self.started_at is not None, status))
        printed_score = (
            f"{self.count} 次仰卧起坐" if self.started_at is not None else "未开测，无成绩"
        )
        print(f"{self.student} | {STATUS_LABELS[status]} | {printed_score} | {reason}", flush=True)

    def lines(self, now: float) -> list[str]:
        if self.status:
            return [
                f"学生：{self.student} | {STATUS_LABELS[self.status]}",
                (
                    f"已确认：{self.count} 次 | 用时：{self.elapsed:.1f}秒"
                    if self.started_at is not None
                    else "未开测，无成绩"
                ),
                ("成绩已保存" if self.saved else "成绩保存失败")
                if self.started_at is not None
                else "",
                self.reason,
                (
                    "请检查存储并重启机位 | Q / Esc：退出"
                    if self.status == "storage_error"
                    else "稍后自动返回待机 | R：调整测试区"
                    if self.automatic
                    else "空格键：下一位学生 | Q / Esc：退出"
                ),
            ]
        if self.prep_until is not None:
            if self.automatic and now >= self.prep_until:
                return ["等待一名运动员躺稳", self.feedback, "Q：结束测试"]
            return [f"准备：{max(0, ceil(self.prep_until - now))}秒", self.feedback, "Q：结束测试"]
        if self.started_at is not None:
            remaining = max(0, ceil(self.started_at + TEST_SECONDS - now))
            return [f"剩余：{remaining}秒 | 仰卧起坐：{self.count}次", self.feedback, "Q：结束测试"]
        if self.automatic:
            return ["自助试测 | 空格键：开始 | R：调整测试区 | Q：退出", self.feedback]
        return [
            f"学生：{self.student or '（按 I 输入编号）'}",
            self.feedback,
            "I：输入学生编号 | 空格键：准备 | Q：退出",
        ]


def run_station(
    station_id, calibration, records, model, silent, record=False, *, auto_camera=None
) -> None:
    automatic = auto_camera is not None
    camera_index = auto_camera if automatic else calibration.camera_index
    window = f"体育馆仰卧起坐 | {station_id}"
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    open_preview(window, image)
    typed = None
    marker_issue = ""
    marker_missing_since = None
    calibration_fault = ""
    last_frame = None
    last_timestamp_ms = -1
    clock_origin = monotonic()
    pending_keys = []
    with CameraFeed(camera_index, retry=automatic) as camera:
        recording = AttemptVideo(
            records.path.parent / "recordings" if record else None,
            source=camera_index,
            camera=camera,
        )
        speech_context = nullcontext() if silent else CameraSpeech()
        with PoseWorker(model, num_poses=4) as detector, speech_context as speech:
            cues = TestSpeech(speech) if speech else None
            attempt = None

            def speak(text):
                if cues is None:
                    return
                if text == "开始":
                    kind = "start"
                elif text.startswith("停止") or text.startswith("测试未开始"):
                    kind = "finish"
                elif text.isdigit() and attempt is not None and attempt.started_at is not None:
                    kind = "count"
                elif text.isdigit():
                    kind = "countdown"
                else:
                    kind = "prompt"
                cues.event(kind, text)

            attempt = GymAttempt(calibration, records, speak) if calibration is not None else None
            queued = callable(getattr(detector, "submit", None))
            queued_attempt = attempt
            stream_id = None
            pose_frame = None
            preview_source = preview_landmarks = preview_calibration = None
            preview_options = preview_display = None

            def flush_inference():
                nonlocal pose_frame
                if queued:
                    detector.flush()
                pose_frame = None

            def observe_result(poses, packet, now):
                nonlocal pose_frame
                captured_at = packet[0]
                if cues and attempt.prep_until is not None:
                    cues.event("countdown", str(max(0, ceil(attempt.prep_until - now))))
                    attempt.start_allowed = not cues.preparation_pending
                attempt.observe(poses, captured_at, now, "")
                pose_frame = packet
                return (
                    captured_at
                    if attempt.started_at is not None
                    and attempt.started_at <= captured_at < attempt.started_at + TEST_SECONDS
                    else None
                )

            def draw_live(frame, landmarks, lines):
                calibration.draw(frame)
                draw_overlay(frame, landmarks, lines)

            def cached_preview(raw, lines, landmarks=None, *, finished=False, regions=True):
                nonlocal \
                    preview_source, \
                    preview_landmarks, \
                    preview_calibration, \
                    preview_options, \
                    preview_display
                options = (tuple(lines), finished, regions)
                if (
                    raw is not preview_source
                    or landmarks is not preview_landmarks
                    or calibration is not preview_calibration
                    or options != preview_options
                ):
                    preview_source, preview_landmarks, preview_calibration = (
                        raw,
                        landmarks,
                        calibration,
                    )
                    preview_options = options
                    preview_display = render_preview(
                        np.full_like(raw, 24) if finished else raw,
                        draw_live if regions and not finished else draw_overlay,
                        lines,
                        landmarks,
                    )
                return preview_display

            try:
                while True:
                    now = monotonic()
                    live = None
                    raw_recording = getattr(recording, "raw_stream", False) is True
                    if raw_recording and attempt is not None and not attempt.status:
                        if attempt.prep_until is not None or attempt.started_at is not None:
                            recording.start(now, f"attempt-{attempt.attempt_id or station_id}")
                        else:
                            recording.finish()
                    latest = camera.latest
                    new_test_frame = None
                    result_frame = None
                    fresh_video_frame = None
                    last_received = received_time(latest, clock_origin)
                    device_issue = camera.error
                    if not device_issue and now - last_received > FRAME_TIMEOUT:
                        device_issue = (
                            "摄像头画面超时，正在等待实时画面。"
                            if automatic
                            else "摄像头画面超时，请检查连接并重启。"
                        )
                    if attempt is None:
                        if latest is None or device_issue:
                            display = cached_preview(
                                image,
                                [device_issue or "正在等待摄像头画面", "Q / Esc：退出"],
                                regions=False,
                            )
                            cv2.imshow(window, display)
                            key = cv2.waitKey(20) & 0xFF
                            if (
                                key in (27, ord("q"), ord("Q"))
                                or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1
                            ):
                                break
                            continue
                        calibration = Calibration.fixed_view(camera_index, latest[1])
                        attempt = GymAttempt(calibration, records, speak, automatic=True)
                    if attempt.result_expired(now) and not (cues and cues.result_pending):
                        attempt = GymAttempt(calibration, records, speak, automatic=True)
                        last_frame = None
                    if attempt is not queued_attempt:
                        flush_inference()
                        queued_attempt = attempt
                    current_stream = stream_identity(latest)
                    if current_stream is not None and current_stream != stream_id:
                        if stream_id is not None:
                            flush_inference()
                            attempt.finish(
                                "equipment_interrupted", "摄像头视频流已重新连接，请重新测试。", now
                            )
                            attempt.tracker.reset()
                            last_frame = None
                        stream_id = current_stream
                    if queued:
                        # Consume scored frames in source timestamp order before
                        # considering a newer frame or sealing the deadline.
                        while not attempt.status and not device_issue:
                            result = detector.take_result()
                            if result is None:
                                break
                            if result.generation != detector.stats["generation"]:
                                continue
                            try:
                                result.raise_for_error()
                                poses = result.poses
                            except PoseWorkerError as error:
                                device_issue = str(error)
                                break
                            packet = result.metadata
                            if stream_identity(packet) != current_stream:
                                continue
                            if now - received_time(packet, clock_origin) > FRAME_TIMEOUT:
                                if attempt.started_at is not None:
                                    device_issue = "姿态识别过慢，请检查当前机位的设备负载。"
                                else:
                                    attempt.feedback = "正在等待新的识别画面"
                                continue
                            new_test_frame = observe_result(poses, packet, now)
                            result_frame = packet
                        deadline = (
                            attempt.started_at + TEST_SECONDS
                            if attempt.started_at is not None
                            else None
                        )
                        reached_deadline = deadline is not None and (
                            now >= deadline or (latest is not None and latest[0] >= deadline)
                        )
                        if (
                            not attempt.status
                            and latest is not None
                            and latest is not last_frame
                            and not device_issue
                        ):
                            last_frame = latest
                            captured_at, image = latest
                            fresh_video_frame = latest
                            if not reached_deadline:
                                if automatic and image.shape[1::-1] != calibration.frame_size:
                                    flush_inference()
                                    attempt.finish(
                                        "equipment_interrupted", "摄像头分辨率已改变。", now
                                    )
                                    calibration = Calibration.fixed_view(camera_index, image)
                                    if not attempt.status:
                                        attempt = GymAttempt(
                                            calibration, records, speak, automatic=True
                                        )
                                else:
                                    marker_issue = calibration.check(image) or ""
                                    if marker_issue:
                                        if marker_missing_since is None:
                                            marker_missing_since = captured_at
                                        if captured_at - marker_missing_since >= MARKER_GRACE:
                                            if "missing" not in marker_issue.lower():
                                                calibration_fault = marker_issue
                                            device_issue = calibration_fault or marker_issue
                                        # Flush older poses before an unusable frame
                                        # interrupts the tracker; never reorder samples.
                                        flush_inference()
                                        attempt.observe([], captured_at, now, marker_issue)
                                    else:
                                        marker_missing_since = None
                                        timestamp_ms = max(
                                            last_timestamp_ms + 1,
                                            round((captured_at - clock_origin) * 1000),
                                        )
                                        last_timestamp_ms = timestamp_ms
                                        detector.submit(image, timestamp_ms, metadata=latest)
                        if reached_deadline and not attempt.status and not device_issue:
                            if not detector.pending_before(last_timestamp_ms):
                                attempt.observe([], deadline, now, "")
                            elif now > deadline + FRAME_TIMEOUT:
                                device_issue = (
                                    "截止时间前的姿态识别未及时完成，请检查设备负载后重新测试。"
                                )
                    elif (
                        not attempt.status
                        and latest is not None
                        and latest is not last_frame
                        and not device_issue
                    ):
                        last_frame = latest
                        captured_at, image = latest
                        if (
                            attempt.started_at is not None
                            and captured_at >= attempt.started_at + TEST_SECONDS
                        ):
                            attempt.observe([], captured_at, now, "")
                        else:
                            if automatic and image.shape[1::-1] != calibration.frame_size:
                                attempt.finish("equipment_interrupted", "摄像头分辨率已改变。", now)
                                calibration = Calibration.fixed_view(camera_index, image)
                                if not attempt.status:
                                    attempt = GymAttempt(
                                        calibration, records, speak, automatic=True
                                    )
                                continue
                            marker_issue = calibration.check(image) or ""
                            if marker_issue:
                                if marker_missing_since is None:
                                    marker_missing_since = captured_at
                                if captured_at - marker_missing_since >= MARKER_GRACE:
                                    if "missing" not in marker_issue.lower():
                                        calibration_fault = marker_issue
                                    device_issue = calibration_fault or marker_issue
                            else:
                                marker_missing_since = None
                            if not (device_issue or calibration_fault):
                                timestamp_ms = max(
                                    last_timestamp_ms + 1,
                                    round((captured_at - clock_origin) * 1000),
                                )
                                last_timestamp_ms = timestamp_ms
                                poses = [] if marker_issue else None
                                if not marker_issue:
                                    live = LivePreview(
                                        camera,
                                        window,
                                        captured_at,
                                        image.shape,
                                        draw_live,
                                        attempt.lines(now),
                                        recording=recording
                                        if record and attempt.started_at is not None
                                        else None,
                                        deadline=attempt.started_at + TEST_SECONDS
                                        if attempt.started_at is not None
                                        else None,
                                        label=f"attempt-{attempt.attempt_id}",
                                    )
                                    recording.set_fps(getattr(camera, "fps", 50))
                                    try:
                                        poses = infer_live(
                                            detector,
                                            image,
                                            timestamp_ms,
                                            window,
                                            pending_keys,
                                            refresh=live.poll,
                                            cancel_on_keys=lambda: (
                                                typed is None
                                                and not (
                                                    not automatic
                                                    and not attempt.status
                                                    and attempt.prep_until is None
                                                    and attempt.attempt_id is None
                                                    and any(
                                                        key in (ord("i"), ord("I"))
                                                        for key in pending_keys
                                                    )
                                                )
                                            ),
                                        )
                                    except InferenceCancelled as stop:
                                        pending_keys[:] = [stop.key]
                                    except PoseWorkerError as error:
                                        device_issue = str(error)
                                now = monotonic()
                                if (
                                    poses is not None
                                    and now - received_time(latest, captured_at) > FRAME_TIMEOUT
                                ):
                                    poses = None
                                    if attempt.started_at is not None:
                                        device_issue = "姿态识别过慢，请检查当前机位的设备负载。"
                                    else:
                                        attempt.feedback = "正在等待新的识别画面"
                                if poses is not None:
                                    if cues and attempt.prep_until is not None:
                                        cues.event(
                                            "countdown", str(max(0, ceil(attempt.prep_until - now)))
                                        )
                                        attempt.start_allowed = not cues.preparation_pending
                                    attempt.observe(poses, captured_at, now, marker_issue)
                                    pose_frame = latest
                                    result_frame = latest
                                    if (
                                        attempt.started_at is not None
                                        and attempt.started_at
                                        <= captured_at
                                        < attempt.started_at + TEST_SECONDS
                                    ):
                                        new_test_frame = captured_at

                    fault = calibration_fault or device_issue
                    if fault and not attempt.status:
                        flush_inference()
                        attempt.finish("equipment_interrupted", fault, now)
                        attempt.feedback = fault

                    if cues:
                        cues.poll()
                    if queued:
                        display = None
                    elif attempt.status:
                        display = np.full_like(image, 24)
                    else:
                        display = image.copy()
                        calibration.draw(display)
                    lines = (
                        attempt.lines(now)
                        if typed is None
                        else [
                            f"学生编号：{typed}_",
                            "回车键：确认 | Esc：取消",
                        ]
                    )
                    if record and not attempt.status:
                        lines.append("已开启录像")
                        if raw_recording:
                            lines.append("原始录像不叠字；成绩提示另存时间记录")
                    display_landmarks = (
                        None
                        if attempt.status or (queued and pose_frame is not latest)
                        else attempt.landmarks
                    )
                    if not queued:
                        draw_overlay(display, display_landmarks, lines)
                    if (
                        record
                        and queued
                        and not raw_recording
                        and fresh_video_frame is not None
                        and attempt.started_at is not None
                        and attempt.started_at
                        <= fresh_video_frame[0]
                        < attempt.started_at + TEST_SECONDS
                    ):
                        video_display = fresh_video_frame[1].copy()
                        draw_live(
                            video_display,
                            attempt.landmarks if pose_frame is fresh_video_frame else None,
                            lines,
                        )
                        recording.set_fps(getattr(camera, "fps", 50))
                        recording.write(
                            video_display, fresh_video_frame[0], f"attempt-{attempt.attempt_id}"
                        )
                    elif record and new_test_frame is not None and (not queued or raw_recording):
                        video_at = new_test_frame
                        if queued and result_frame is not None:
                            video_display = result_frame[1]
                            if not raw_recording:
                                video_display = video_display.copy()
                                calibration.draw(video_display)
                                draw_overlay(video_display, attempt.landmarks, lines)
                        elif record and attempt.status:
                            final_frame = image.copy()
                            calibration.draw(final_frame)
                            draw_overlay(final_frame, attempt.landmarks, attempt.lines(now))
                            video_display = final_frame
                        else:
                            video_display = display
                        if live is not None and live.frames:
                            video_at = live.frames[-1][0]
                            video_display = live.display(lines, full_resolution=True)
                        if video_at < attempt.started_at + TEST_SECONDS:
                            recording.write(
                                video_display, video_at, f"attempt-{attempt.attempt_id}"
                            )
                            if raw_recording:
                                recording.note(
                                    new_test_frame,
                                    lines,
                                    count=attempt.count,
                                    attempt_id=attempt.attempt_id,
                                    status=attempt.status,
                                    frame=result_frame,
                                )
                    if attempt.status:
                        if raw_recording:
                            recording.note(
                                now, lines, count=attempt.count, status=attempt.status, final=True
                            )
                        recording.finish()
                        flush_inference()
                    if record and (attempt.started_at is not None or attempt.status):
                        video_error = recording.error
                        if isinstance(video_error, str) and video_error:
                            lines.append("录像保存失败：" + video_error)
                            if not queued:
                                draw_overlay(display, None, lines)
                        elif attempt.status and recording.last_saved_path is not None:
                            lines.append("录像已保存：" + recording.last_saved_path.name)
                            if not queued:
                                draw_overlay(display, None, lines)
                    if queued:
                        display = cached_preview(
                            image, lines, display_landmarks, finished=bool(attempt.status)
                        )
                    if live is not None and live.frames and not attempt.status:
                        display = live.display(lines)
                    cv2.imshow(window, display)
                    key = (
                        pending_keys.pop(0)
                        if pending_keys
                        else cv2.waitKey(20 if attempt.status else 5) & 0xFF
                    )
                    if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                        break
                    if typed is not None:
                        if key in (10, 13) and typed:
                            attempt.student, typed = typed, None
                        elif key == 27:
                            typed = None
                        elif key in (8, 127):
                            typed = typed[:-1]
                        elif (
                            key < 128
                            and len(typed) < 24
                            and re.fullmatch(r"[A-Za-z0-9_-]", chr(key))
                        ):
                            typed += chr(key)
                        continue
                    if key == 27:
                        flush_inference()
                        break
                    if key in (ord("q"), ord("Q")):
                        flush_inference()
                        if attempt.status or not (attempt.prep_until or attempt.attempt_id):
                            break
                        attempt.finish("early_stop", "操作员已提前结束测试。", monotonic())
                    elif (
                        key in (ord("r"), ord("R"))
                        and automatic
                        and attempt.status != "storage_error"
                        and (
                            attempt.status
                            or (attempt.prep_until is None and attempt.started_at is None)
                        )
                        and latest is not None
                    ):
                        try:
                            selected = CameraRegion.select(latest[1])
                        except ValueError as error:
                            attempt.feedback = str(error)
                        else:
                            if selected is not None:
                                flush_inference()
                                recording.finish()
                                calibration = Calibration(
                                    camera_index,
                                    selected.frame_size,
                                    selected.hip_zone,
                                    selected.motion_zone,
                                    None,
                                )
                                attempt = GymAttempt(calibration, records, speak, automatic=True)
                                attempt.feedback = "测试区已选定，按空格键准备。"
                                last_frame = None
                    elif key == ord(" "):
                        if cues and cues.result_pending:
                            continue
                        if attempt.status == "storage_error":
                            continue
                        if attempt.status and not automatic:
                            attempt = GymAttempt(calibration, records, speak)
                            last_frame = None
                        elif not (marker_issue or fault) and last_frame is not None:
                            flush_inference()
                            attempt.prepare(monotonic())
                    elif (
                        not automatic
                        and key in (ord("i"), ord("I"))
                        and not (attempt.status or attempt.prep_until or attempt.attempt_id)
                    ):
                        typed = attempt.student
            finally:
                try:
                    if attempt is not None:
                        attempt.finish(
                            "equipment_interrupted", "测试完成前机位已关闭。", monotonic()
                        )
                finally:
                    recording.finish()
                    if cues:
                        cues.wait()


def main() -> int:
    parser = ChineseArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "gym-data")
    commands = parser.add_subparsers(dest="command", required=True)
    markers = commands.add_parser("markers", help="生成包含两个校准标记的打印图片")
    markers.add_argument("output", type=Path)
    markers.add_argument(
        "--ids",
        type=int,
        nargs=2,
        default=(0, 1),
        metavar=("FIRST", "SECOND"),
        help="当前机位专用的标记对（0–49 范围内两个不同编号）",
    )
    setup = commands.add_parser("calibrate", help="校准一张垫子及其固定摄像头")
    setup.add_argument("station")
    setup.add_argument("--camera", type=parse_camera_source, default=0, help=SOURCE_HELP)
    setup.add_argument("--ids", type=int, nargs=2, default=(0, 1), metavar=("FIRST", "SECOND"))
    run = commands.add_parser("run", help="运行体育馆测试机位")
    run.add_argument("station")
    run.add_argument("--auto", action="store_true", help="使用固定摄像头取景进行自助试测")
    run.add_argument(
        "--camera", type=parse_camera_source, help=SOURCE_HELP + "（仅用于 run --auto；默认：0）"
    )
    run.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    run.add_argument("--silent", action="store_true", help="仅显示画面提示，关闭语音")
    run.add_argument("--record", action="store_true", help="将每轮现场测试保存为本地 MP4 录像")
    export = commands.add_parser("export", help="将本地测试记录导出为 CSV")
    export.add_argument("station")
    export.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command != "markers" and not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_-]{0,23}", args.station
    ):
        parser.error("机位编号应为 1–24 位英文字母、数字、下划线或短横线。")
    if args.command == "run" and args.camera is not None and not args.auto:
        parser.error("--camera 仅用于 run --auto；其他模式使用已保存校准中的摄像头。")
    try:
        if args.command == "markers":
            write_markers(args.output, args.ids)
        else:
            config = args.data_dir / args.station / "calibration.json"
            database = config.with_name("attempts.sqlite3")
            if args.command == "export":
                export_csv(database, args.output)
            elif args.command == "calibrate":
                with reserve_camera(args.data_dir, args.camera):
                    calibrate(args.camera, config, args.ids)
            else:
                if not args.model.is_file():
                    raise ValueError(f"未找到模型：{args.model}，请参阅 README.md。")
                auto_camera = (args.camera if args.camera is not None else 0) if args.auto else None
                calibration = None if args.auto else Calibration.load(config)
                with StationRecords(database, args.station) as records:
                    try:
                        run_station(
                            args.station,
                            calibration,
                            records,
                            args.model,
                            args.silent,
                            args.record,
                            auto_camera=auto_camera,
                        )
                    finally:
                        cv2.destroyAllWindows()
    except (ValueError, RuntimeError, OSError, sqlite3.Error, cv2.error) as error:
        print(f"错误：{error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
