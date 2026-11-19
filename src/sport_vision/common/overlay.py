"""中文画面提示与骨骼绘制，不创建窗口。"""

import cv2
import mediapipe as mp

from sport_vision.common.ui_text import put_text, wrap_text


def draw_overlay(frame, landmarks, lines: list[str]) -> None:
    height, width = frame.shape[:2]
    scale = max(0.45, min(width, height) / 700)
    thickness = max(1, round(2 * scale))

    points = {
        index: (round(point.x), round(point.y))
        for index, point in enumerate(landmarks or ())
        if point.visibility >= 0.5 and 0 <= point.x < width and 0 <= point.y < height
    }
    for connection in mp.tasks.vision.PoseLandmarksConnections.POSE_LANDMARKS:
        if connection.start in points and connection.end in points:
            cv2.line(
                frame,
                points[connection.start],
                points[connection.end],
                (65, 220, 120),
                thickness,
                cv2.LINE_AA,
            )
    for point in points.values():
        cv2.circle(frame, point, max(2, round(4 * scale)), (0, 205, 255), -1, cv2.LINE_AA)

    margin = max(4, round(12 * scale))
    line_height = max(17, round(30 * scale))
    wrapped = [part for line in lines for part in wrap_text(line, width - 2 * margin, scale)]
    for row, line in enumerate(wrapped, start=1):
        origin = (margin, line_height * row)
        if origin[1] >= height:
            break
        put_text(
            frame,
            line,
            origin,
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (18, 18, 18),
            thickness + 3,
            cv2.LINE_AA,
        )
        put_text(
            frame,
            line,
            origin,
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )
