"""画面显示与校准交互，坐标始终对应原始视频。"""

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QMouseEvent, QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget


def video_rect(width: int, height: int, frame_width: int, frame_height: int) -> QRectF:
    """计算保持长宽比后的画面区域（不包含两侧留白）。"""
    if min(width, height, frame_width, frame_height) <= 0:
        return QRectF()
    ratio = min(width / frame_width, height / frame_height)
    actual_width, actual_height = frame_width * ratio, frame_height * ratio
    return QRectF(
        (width - actual_width) / 2, (height - actual_height) / 2, actual_width, actual_height
    )


class VideoPreview(QWidget):
    line_selected = Signal(list)
    region_selected = Signal(list)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(420, 280)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.image = QImage()
        self.calibration_mode: str | None = None
        self.points: list[QPointF] = []
        self.bar_line: list[float] | None = None
        self.test_region: list[float] | None = None
        self._drag_end: QPointF | None = None

    @property
    def calibrating(self) -> bool:
        return self.calibration_mode is not None

    def set_frame(self, frame) -> None:
        if frame is None:
            return
        import numpy as np

        frame = np.ascontiguousarray(frame)
        height, width = frame.shape[:2]
        self.image = QImage(
            frame.data, width, height, frame.strides[0], QImage.Format_BGR888
        ).copy()
        self.update()

    def start_calibration(self, mode: str = "bar") -> None:
        self.calibration_mode = mode
        self.points.clear()
        self._drag_end = None
        self.setCursor(Qt.CrossCursor)
        self.update()

    def cancel_calibration(self) -> None:
        self.calibration_mode = None
        self.points.clear()
        self._drag_end = None
        self.unsetCursor()
        self.update()

    def image_point(self, position: QPointF) -> QPointF | None:
        area = video_rect(self.width(), self.height(), self.image.width(), self.image.height())
        if area.isEmpty() or not area.contains(position):
            return None
        return QPointF(
            (position.x() - area.x()) * self.image.width() / area.width(),
            (position.y() - area.y()) * self.image.height() / area.height(),
        )

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if not self.calibrating or event.button() != Qt.LeftButton:
            return super().mousePressEvent(event)
        point = self.image_point(event.position())
        if point is None:
            return
        if self.calibration_mode == "region":
            self.points[:] = [point]
            self._drag_end = point
            self.update()
            return
        self.points.append(point)
        if len(self.points) == 2:
            first, second = self.points
            if abs(first.x() - second.x()) < 10:
                self.points.clear()
            else:
                line = [first.x(), first.y(), second.x(), second.y()]
                self.cancel_calibration()
                self.line_selected.emit(line)
        self.update()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self.calibration_mode != "region" or not self.points:
            return super().mouseMoveEvent(event)
        self._drag_end = self.image_point(event.position())
        self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self.calibration_mode != "region" or not self.points or event.button() != Qt.LeftButton:
            return super().mouseReleaseEvent(event)
        first = self.points.pop()
        last = self.image_point(event.position())
        self._drag_end = None
        if last is not None:
            region = QRectF(first, last).normalized()
            if min(region.width(), region.height()) >= 10:
                self.cancel_calibration()
                self.region_selected.emit(
                    [region.left(), region.top(), region.right(), region.bottom()]
                )
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), QColor("#122130"))
        if self.image.isNull():
            painter.setPen(QColor("#b8c9d8"))
            painter.drawText(self.rect(), Qt.AlignCenter, getattr(self, "empty_text", "连接摄像头"))
            return
        area = video_rect(self.width(), self.height(), self.image.width(), self.image.height())
        painter.drawImage(area, self.image)
        painter.setPen(QPen(QColor("#39dcc8"), 3))

        def transform(x: float, y: float) -> QPointF:
            return QPointF(
                area.x() + x * area.width() / self.image.width(),
                area.y() + y * area.height() / self.image.height(),
            )

        if self.bar_line:
            x1, y1, x2, y2 = self.bar_line
            painter.drawLine(transform(x1, y1), transform(x2, y2))
        painter.setPen(QPen(QColor("#ffc46b"), 2))
        if self.test_region:
            left, top, right, bottom = self.test_region
            painter.drawRect(QRectF(transform(left, top), transform(right, bottom)))
        if self._drag_end is not None and self.points:
            first = self.points[0]
            last = self._drag_end
            painter.drawRect(
                QRectF(transform(first.x(), first.y()), transform(last.x(), last.y())).normalized()
            )
        painter.setPen(QPen(QColor("#39dcc8"), 3))
        for point in self.points:
            painter.drawEllipse(transform(point.x(), point.y()), 5, 5)
