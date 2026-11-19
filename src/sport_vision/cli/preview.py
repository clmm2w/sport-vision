"""旧命令行实时预览的 HighGUI 适配。"""

import cv2

from sport_vision.vision.pose_worker import InferenceCancelled


def open_preview(window: str, frame) -> None:
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    height, width = frame.shape[:2]
    scale = min(1, 1100 / width, 720 / height)
    cv2.resizeWindow(window, round(width * scale), round(height * scale))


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
