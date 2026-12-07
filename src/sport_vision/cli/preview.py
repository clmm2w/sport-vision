"""旧命令行实时预览的 HighGUI 适配。"""

import cv2
import numpy as np
from typing import Literal

from sport_vision.common.ui_text import put_text, wrap_text
from sport_vision.media.playback import VideoFrame, VideoPlayback
from sport_vision.vision.pose_worker import InferenceCancelled


def open_preview(window: str, frame) -> None:
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    height, width = frame.shape[:2]
    scale = min(1, 1100 / width, 720 / height)
    cv2.resizeWindow(window, round(width * scale), round(height * scale))


def select_video_points(
    window: str,
    player: VideoPlayback,
    frame: VideoFrame,
    prompts: tuple[str, ...],
    *,
    suggestion: tuple[float, float] | None = None,
    confirmation: str = "回车确认所选位置",
    allow_skip: bool = False,
) -> tuple[VideoFrame, list[tuple[float, float]]] | Literal["skip"] | None:
    """在可逐帧回看的原图上点选坐标，关闭窗口即取消。"""
    height, width = frame[1].shape[:2]
    scale = min(1, 1200 / width, 640 / height)
    view_width, view_height = max(1, round(width * scale)), max(1, round(height * scale))
    canvas_width = max(500, view_width)
    points: list[tuple[float, float]] = []
    suggestion_time = frame[0]

    def display_point(point):
        x, y = point
        return (
            round((x + 0.5) * view_width / width - 0.5),
            round((y + 0.5) * view_height / height - 0.5),
        )

    def mouse(event, x, y, _flags, _parameter):
        if (
            event == cv2.EVENT_LBUTTONDOWN
            and len(points) < len(prompts)
            and 0 <= x < view_width
            and 0 <= y < view_height
        ):
            points.append(
                ((x + 0.5) * width / view_width - 0.5, (y + 0.5) * height / view_height - 0.5)
            )

    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    try:
        cv2.setMouseCallback(window, mouse)
        while True:
            timestamp, image = frame
            prompt = prompts[len(points)] if len(points) < len(prompts) else confirmation
            show_suggestion = suggestion is not None and timestamp == suggestion_time and not points
            if show_suggestion:
                prompt += "橙色十字是自动建议。"
            lines = wrap_text(prompt, canvas_width - 24, scale=0.7)
            canvas = np.full((view_height + 54 + 24 * len(lines), canvas_width, 3), 28, np.uint8)
            canvas[:view_height, :view_width] = cv2.resize(
                image, (view_width, view_height), interpolation=cv2.INTER_AREA
            )
            if show_suggestion:
                cv2.drawMarker(
                    canvas, display_point(suggestion), (0, 165, 255), cv2.MARKER_CROSS, 19, 2
                )
            for index, point in enumerate(points, start=1):
                x, y = display_point(point)
                cv2.drawMarker(canvas, (x, y), (0, 225, 255), cv2.MARKER_CROSS, 15, 2)
                put_text(canvas, str(index), (x + 9, y - 5), font_scale=0.6)
            for index, line in enumerate(lines):
                put_text(canvas, line, (12, view_height + 24 * (index + 1)), font_scale=0.7)
            keys = "A / D 逐帧   R 重选   " + ("S 跳过   " if allow_skip else "") + "Esc 退出"
            put_text(
                canvas,
                f"{timestamp:.3f} 秒  {keys}",
                (12, view_height + 24 * len(lines) + 28),
                font_scale=0.62,
            )
            cv2.imshow(window, canvas)
            key = cv2.waitKey(25) & 0xFF
            if (
                key in (27, ord("q"), ord("Q"))
                or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1
            ):
                return None
            if allow_skip and key in (ord("s"), ord("S")):
                return "skip"
            if key in (10, 13) and len(points) == len(prompts):
                return frame, points
            if key in (ord("r"), ord("R")):
                points.clear()
            if key in (ord("a"), ord("A"), ord("d"), ord("D")):
                other = (
                    player.previous_frame() if key in (ord("a"), ord("A")) else player.next_frame()
                )
                if other is not None:
                    frame = other
                    points.clear()
    finally:
        try:
            cv2.destroyWindow(window)
        except cv2.error:
            pass


def infer_live(
    worker, frame, timestamp_ms, window, pending_keys, *, cancel_on_keys=True, refresh=None
):
    """Pump window events while an isolated model is processing one capture."""

    def poll():
        key = cv2.waitKey(1) & 0xFF
        if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
            raise InferenceCancelled(27)
        can_cancel = cancel_on_keys() if callable(cancel_on_keys) else cancel_on_keys
        if can_cancel and key in (27, ord("q"), ord("Q")):
            raise InferenceCancelled(key)
        if key != 255:
            pending_keys.append(key)
        if refresh is not None:
            refresh()

    return worker.infer(frame, timestamp_ms, poll=poll)
