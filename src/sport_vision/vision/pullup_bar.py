"""Teacher selection of the pull-up bar's upper edge on a frozen frame."""

import cv2
from sport_vision.common.ui_text import put_text
import numpy as np

from sport_vision.vision.pullup_vision import BarLine


SELECT_WINDOW = "标记引体向上横杠上沿"


def selection_preview(frame, points=(), cursor=None, error=""):
    """Render at a known size so mouse coordinates map to original pixels."""
    height, width = frame.shape[:2]
    scale = min(1.0, 1100 / width, 600 / height)
    image_width, image_height = max(1, round(width * scale)), max(1, round(height * scale))
    preview = cv2.resize(frame, (image_width, image_height))
    color = (30, 230, 255)

    def pixel(point):
        return round(point[0] * image_width / width), round(point[1] * image_height / height)

    shown = list(points)
    if len(shown) == 1 and cursor is not None:
        shown.append(cursor)
    if len(shown) == 2:
        cv2.line(preview, pixel(shown[0]), pixel(shown[1]), color, 2, cv2.LINE_AA)
    for point in points:
        cv2.circle(preview, pixel(point), 5, color, -1, cv2.LINE_AA)
    hints = [
        "标记横杠上沿：请依次点击两端。",
        "标线需覆盖双手，允许轻微倾斜。",
        "回车键：确认 | R：重画 | Esc / Q：取消",
    ]
    if error:
        hints.append(error)
    # Put instructions below the image so even a high bar stays visible.
    panel_width = max(520, image_width)
    canvas = np.zeros((image_height + 26 * len(hints) + 12, panel_width, 3), dtype=np.uint8)
    canvas[:image_height, :image_width] = preview
    for row, hint in enumerate(hints):
        put_text(
            canvas,
            hint,
            (10, image_height + 25 + 26 * row),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (80, 150, 255) if error and row == len(hints) - 1 else (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
    return canvas, (image_width, image_height)


def select_bar(frame, current=None):
    """Return a validated original-pixel line, or None when cancelled."""
    height, width = frame.shape[:2]
    if height <= 0 or width <= 0:
        raise ValueError("标记横杠前需要有效的画面。")
    points = [] if current is None else [(current.x1, current.y1), (current.x2, current.y2)]
    cursor = None
    error = ""
    _, (image_width, image_height) = selection_preview(frame)

    def mouse(event, x, y, flags, data):
        nonlocal cursor, error
        if event == cv2.EVENT_RBUTTONDOWN:
            points.clear()
            error = ""
        if not (0 <= x < image_width and 0 <= y < image_height):
            cursor = None
            return
        point = (x * width / image_width, y * height / image_height)
        cursor = point
        if event == cv2.EVENT_LBUTTONDOWN:
            if len(points) == 2:
                points.clear()
            points.append(point)
            error = ""

    opened = False
    try:
        # Display pixels are explicit; resizing the native window is disabled.
        cv2.namedWindow(SELECT_WINDOW, cv2.WINDOW_AUTOSIZE)
        opened = True
        cv2.setMouseCallback(SELECT_WINDOW, mouse)
        while True:
            preview, _ = selection_preview(frame, points, cursor, error)
            cv2.imshow(SELECT_WINDOW, preview)
            key = cv2.waitKey(20) & 0xFF
            if (
                key in (27, ord("q"), ord("Q"))
                or cv2.getWindowProperty(SELECT_WINDOW, cv2.WND_PROP_VISIBLE) < 1
            ):
                return None
            if key in (ord("r"), ord("R")):
                points.clear()
                cursor = None
                error = ""
            if key in (10, 13):
                if len(points) != 2:
                    error = "请先选择两个端点。"
                    continue
                try:
                    return BarLine(*points[0], *points[1]).validate(frame)
                except ValueError:
                    error = "标线无效，请选择足够长且接近水平的横杠上沿。"
    finally:
        if opened:
            cv2.destroyWindow(SELECT_WINDOW)
