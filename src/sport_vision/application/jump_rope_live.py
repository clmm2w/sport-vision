"""单人跳绳现场计时、计数与录像。"""

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from time import monotonic, sleep
from typing import Literal

import numpy as np

from sport_vision.application.jump_rope import (
    CALIBRATION_MS,
    JumpRopeBody,
    JumpRopeScoring,
    body_from_poses,
    calibrate_standing,
)
from sport_vision.camera.camera_feed import CameraFeed
from sport_vision.camera.camera_frames import received_time
from sport_vision.exercises.jump_rope import JumpRopeResult
from sport_vision.media.situp_recording import AsyncAttemptVideo
from sport_vision.vision.jump_rope import Facing
from sport_vision.vision.pose_worker import QueuedPoseWorker


_COUNTDOWN_MS = 3000
_READY_TIMEOUT_MS = 45_000
_CAMERA_TIMEOUT_MS = 4000
_DRAIN_MS = 650


@dataclass(frozen=True)
class LiveJumpRope:
    duration_ms: int
    planned_duration_ms: int
    result: JumpRopeResult
    video: Path | None
    video_start_offset_ms: int | None
    recording_error: str
    recording_dropped_frames: int
    status: str


@dataclass(frozen=True)
class LivePreviewState:
    phase: str
    remaining_ms: int
    count: int


def run_live(
    source: int,
    model: Path,
    directory: Path,
    *,
    duration_ms: int,
    facing: Facing,
    rope_hue: int,
    notify: Callable[[str], None],
    preview: Callable[[np.ndarray | None, LivePreviewState], Literal["start", "stop"] | None]
    | None = None,
) -> LiveJumpRope | None:
    if not model.is_file():
        raise ValueError("找不到人体姿态模型，请检查模型文件路径。")

    ready_by = round(monotonic() * 1000) + _READY_TIMEOUT_MS
    samples: deque[tuple[int, JumpRopeBody]] = deque()
    last_frame_ms = first_recorded_ms = None
    start_ms = None
    scoring = standing = None
    recorder = AsyncAttemptVideo(directory)
    countdown = None
    armed = preview is None
    announced = False
    cutoff_announced = False
    finish_status = "completed"
    count = 0
    actual_duration = duration_ms
    if preview is None:
        notify("请在镜头前侧身站稳，确保全身和脚下地面入镜。站姿确认后自动倒数。")
    else:
        notify("请在预览中确认取景，按空格准备，然后到镜头前侧身站稳。")

    with (
        CameraFeed(source, read_grace=3) as camera,
        QueuedPoseWorker(model, num_poses=2) as worker,
    ):
        try:
            while True:
                now = monotonic()
                now_ms = round(now * 1000)
                frame = camera.latest
                if camera.error or (
                    frame is not None
                    and now_ms - round(received_time(frame, now) * 1000) > _CAMERA_TIMEOUT_MS
                ):
                    if not announced:
                        raise ValueError(
                            "电脑摄像头没有返回画面。请确认摄像头可在其他应用预览，"
                            "关闭占用摄像头的应用，并检查终端的摄像头权限。"
                        )
                    finish_status = "equipment_interrupted"
                    break
                if start_ms is None and now_ms >= ready_by and (preview is None or frame is None):
                    raise ValueError("未能完成站姿确认，请检查光线和取景后重试。")
                if start_ms is not None:
                    offset = now_ms - start_ms
                    if offset < 0:
                        remaining = (-offset + 999) // 1000
                        if remaining != countdown:
                            countdown = remaining
                            notify(f"预备，{remaining} 秒后开始。")
                    elif not announced:
                        announced = True
                        notify("开始。已确认 0 次。")
                    if offset >= duration_ms and not cutoff_announced:
                        cutoff_announced = True
                        notify("时间到，正在保存录像。")
                    if offset >= duration_ms + _DRAIN_MS:
                        break

                result = worker.take_result()
                if result is not None:
                    if result.error is not None:
                        if not announced:
                            raise ValueError("姿态识别启动失败，请检查模型文件。")
                        finish_status = "equipment_interrupted"
                        break
                    body = body_from_poses(result.poses)
                    timestamp = result.timestamp_ms
                    if scoring is None:
                        standing = None
                        if body is None:
                            samples.clear()
                        else:
                            samples.append((timestamp, body))
                            while samples and timestamp - samples[0][0] > CALIBRATION_MS:
                                samples.popleft()
                            if samples and timestamp - samples[0][0] >= CALIBRATION_MS * 0.8:
                                try:
                                    standing = calibrate_standing(list(samples))
                                except ValueError:
                                    pass  # Keep waiting for a stable standing window.
                    elif (
                        timestamp < start_ms + duration_ms + scoring.counter.config.max_airborne_ms
                    ):
                        relative = timestamp - start_ms
                        scoring.add_pose(relative, body)
                        current = scoring.advance(relative, duration_ms)
                        for confirmed in range(count + 1, current.count + 1):
                            notify(f"已确认 {confirmed} 次。")
                        count = current.count

                if frame is not None:
                    captured, image = frame
                    timestamp = round(captured * 1000)
                    if last_frame_ms is None or timestamp > last_frame_ms:
                        last_frame_ms = timestamp
                        relative = timestamp - start_ms if start_ms is not None else None
                        if (
                            scoring is None
                            or relative < duration_ms + scoring.counter.config.max_airborne_ms
                        ):
                            worker.submit(image, timestamp)
                            if scoring is not None:
                                scoring.add_frame(relative, image)
                        if relative is not None and 0 <= relative < duration_ms:
                            recorder.write(image, captured, "jump-rope")
                            if first_recorded_ms is None:
                                first_recorded_ms = relative
                if start_ms is None:
                    ready = standing is not None and now_ms - samples[-1][0] <= 250
                    state = LivePreviewState("align" if armed else "waiting", duration_ms, count)
                elif now_ms < start_ms:
                    state = LivePreviewState("prep", start_ms - now_ms, count)
                else:
                    remaining = max(0, duration_ms - (now_ms - start_ms))
                    state = LivePreviewState("running" if remaining else "saving", remaining, count)
                action = (
                    preview(frame[1] if frame is not None else None, state) if preview else None
                )
                if action == "stop":
                    raise KeyboardInterrupt
                if action == "start":
                    armed = True
                if start_ms is None and armed and ready:
                    start_ms = round(monotonic() * 1000) + _COUNTDOWN_MS
                    recorder.set_fps(camera.fps)
                    scoring = JumpRopeScoring(standing, facing, rope_hue)
                    timestamp, body = samples[-1]
                    scoring.add_pose(timestamp - start_ms, body)
                sleep(0.004)
        except KeyboardInterrupt:
            if not announced:
                return None
            finish_status = "early_stop"
        finally:
            try:
                if announced:
                    actual_duration = min(duration_ms, max(0, round(monotonic() * 1000) - start_ms))
                    if finish_status == "equipment_interrupted":
                        scoring.counter.report_issue("电脑摄像头采集或姿态识别中断")
                    if first_recorded_ms is None:
                        scoring.counter.report_issue("未收到计分时段的摄像头画面")
                    result = scoring.counter.finish(actual_duration)
            finally:
                recorder.finish()

    return LiveJumpRope(
        duration_ms=actual_duration,
        planned_duration_ms=duration_ms,
        result=result,
        video=recorder.last_saved_path,
        video_start_offset_ms=first_recorded_ms,
        recording_error=recorder.error,
        recording_dropped_frames=recorder.dropped_frames,
        status=finish_status,
    )
