"""单人跳绳的实时取景和计分预览。"""

from time import monotonic, sleep

import cv2
import numpy as np

from sport_vision.application.jump_rope_live import LivePreviewState
from sport_vision.common.ui_text import put_text, wrap_text


_TITLE = "单人跳绳"
_SIZE = (900, 648)
_PHASE_TEXT = {
    "waiting": ("取景", "全身和脚下地面入镜后，按空格或回车准备。"),
    "align": ("等待就位", "请到镜头前侧身站稳，确认就位后会自动倒数。"),
    "prep": ("预备", "看到测试中提示后起跳。"),
    "running": ("测试中", "按 Esc 可提前结束并保存录像。"),
    "saving": ("正在保存", "本轮计时已结束。"),
    "saved": ("录像已保存", "按 Esc 或关闭窗口退出。"),
    "failed": ("录像保存失败", "请查看终端提示。按 Esc 或关闭窗口退出。"),
}


def render(frame: np.ndarray | None, state: LivePreviewState) -> np.ndarray:
    width, height = _SIZE
    canvas = np.full((height, width, 3), (28, 25, 23), np.uint8)
    top, bottom = 84, 594
    canvas[top:bottom] = (13, 12, 11)
    if frame is not None:
        fh, fw = frame.shape[:2]
        scale = min(width / fw, (bottom - top) / fh)
        w, h = max(1, round(fw * scale)), max(1, round(fh * scale))
        x, y = (width - w) // 2, top + (bottom - top - h) // 2
        canvas[y : y + h, x : x + w] = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
    else:
        put_text(canvas, "正在连接电脑摄像头", (337, 346), font_scale=0.95)
    title, tip = _PHASE_TEXT[state.phase]
    accent = (192, 223, 105)
    put_text(canvas, f"{state.count} 次", (24, 58), font_scale=1.7)
    put_text(canvas, title, (318, 53), font_scale=1.2, color=accent)
    seconds = (state.remaining_ms + 999) // 1000
    put_text(canvas, f"{seconds // 60:02}:{seconds % 60:02}", (730, 57), font_scale=1.55)
    for i, line in enumerate(wrap_text(tip, width - 48, scale=0.78)):
        put_text(canvas, line, (24, 624 + i * 22), font_scale=0.78)
    return canvas


class JumpRopePreview:
    def __init__(self):
        self._open = False
        self._drawn = float("-inf")
        self._frame = None

    def __call__(self, frame, state):
        try:
            if not self._open:
                cv2.namedWindow(_TITLE, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
                self._open = True
                cv2.resizeWindow(_TITLE, *_SIZE)
            if frame is not None:
                self._frame = frame
            now = monotonic()
            if now - self._drawn >= 1 / 30:
                cv2.imshow(_TITLE, render(self._frame, state))
                self._drawn = now
            key = cv2.waitKey(1) & 0xFF
            visible = cv2.getWindowProperty(_TITLE, cv2.WND_PROP_VISIBLE)
        except cv2.error:
            if self._drawn == float("-inf"):
                raise ValueError("无法打开预览窗口。可以加 --no-preview 使用终端模式。") from None
            visible, key = 0, 255
        if visible < 1 or key in (27, ord("q"), ord("Q")):
            self.close()
            return "stop"
        if key in (10, 13, 32):
            return "start"
        return None

    def show_result(self, count, saved):
        while self._open:
            action = self(None, LivePreviewState("saved" if saved else "failed", 0, count))
            if action is not None:
                break
            sleep(0.02)

    def close(self):
        if self._open:
            self._open = False
            try:
                cv2.destroyWindow(_TITLE)
            except cv2.error:
                pass
