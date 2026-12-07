"""在一张空垫录像帧上建立并保存立定跳远标定。"""

from pathlib import Path

from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from sport_vision.application.long_jump_setup import JumpSetup, save_jump_setup
from sport_vision.common.paths import CLIENT_DIR
from sport_vision.desktop.playback import PlaybackWidget
from sport_vision.desktop.widgets import VideoPreview, video_rect
from sport_vision.media.playback import VideoFrame
from sport_vision.vision.long_jump_calibration import (
    MatCalibration,
    MatScaleLine,
    Point,
    SegmentedMatCalibration,
)


class _CalibrationPreview(VideoPreview):
    point_selected = Signal(float, float)

    def __init__(self) -> None:
        super().__init__()
        self.empty_text = "正在打开录像…"
        self.selectable = False
        self.offset = (0, 0)
        self.corners: tuple[Point, ...] = ()
        self.lines: tuple[MatScaleLine, ...] = ()
        self.pending: Point | None = None

    def mousePressEvent(self, event) -> None:
        if self.selectable and event.button() == Qt.LeftButton:
            point = self.image_point(event.position())
            if point is not None:
                self.point_selected.emit(point.x() + self.offset[0], point.y() + self.offset[1])
                return
        super().mousePressEvent(event)

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        if self.image.isNull():
            return
        area = video_rect(self.width(), self.height(), self.image.width(), self.image.height())

        def display(point: Point) -> QPointF:
            return QPointF(
                area.left() + (point[0] - self.offset[0]) * area.width() / self.image.width(),
                area.top() + (point[1] - self.offset[1]) * area.height() / self.image.height(),
            )

        with QPainter(self) as painter:
            painter.setRenderHint(QPainter.Antialiasing)
            painter.setClipRect(area)
            painter.setPen(QPen(QColor("#39dcc8"), 2))
            for left, right in zip(self.corners, self.corners[1:]):
                painter.drawLine(display(left), display(right))
            if len(self.corners) == 4:
                painter.drawLine(display(self.corners[-1]), display(self.corners[0]))
            for point in self.corners:
                painter.drawEllipse(display(point), 4, 4)
            painter.setPen(QPen(QColor("#ffc46b"), 2))
            for line in self.lines:
                painter.drawLine(display(line.far), display(line.near))
                for point in (line.far, line.near):
                    painter.drawEllipse(display(point), 4, 4)
            if self.pending is not None:
                painter.drawEllipse(display(self.pending), 4, 4)


class JumpCalibrationDialog(QDialog):
    saved = Signal(object)

    def __init__(
        self, video: Path, parent: QWidget | None = None, *, directory: Path = CLIENT_DIR
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("立定跳远空垫标定")
        self.resize(1100, 740)
        self.video = Path(video)
        self.directory = Path(directory)
        self.preview = _CalibrationPreview()
        self.player = PlaybackWidget(str(self.video), self, preview=self.preview)
        self._shown: VideoFrame | None = None
        self._frozen: VideoFrame | None = None
        self._geometry: MatCalibration | None = None
        self._corners: list[Point] = []
        self._lines: list[MatScaleLine] = []
        self._active_scale: float | None = None
        self._far: Point | None = None
        self._saved_path: Path | None = None
        self._saving = self._closing = self._closed = False

        self.freeze = QPushButton("锁定空垫帧")
        self.end_cm = self._centimeters(1, 1000, 250)
        self.scale_cm = self._centimeters(0.1, 249.9, 150)
        self.add_scale = QPushButton("添加刻度线")
        self.zoom = QCheckBox("放大垫面")
        self.undo = QPushButton("撤销")
        self.reset = QPushButton("重选四点")
        self.save_button = QPushButton("保存标定…")
        self.close_button = QPushButton("关闭")
        self.message = QLabel()
        self.message.setWordWrap(True)

        layout = QVBoxLayout(self)
        layout.addWidget(self.player, 1)
        frame_controls = QHBoxLayout()
        for widget in (self.freeze, QLabel("末端刻度"), self.end_cm, self.zoom):
            frame_controls.addWidget(widget)
        frame_controls.addStretch()
        layout.addLayout(frame_controls)
        layout.addWidget(self.message)
        point_controls = QHBoxLayout()
        for widget in (self.scale_cm, self.add_scale, self.undo, self.reset):
            point_controls.addWidget(widget)
        point_controls.addStretch()
        point_controls.addWidget(self.save_button)
        point_controls.addWidget(self.close_button)
        layout.addLayout(point_controls)

        for button in self.findChildren(QPushButton):
            button.setAutoDefault(False)
        self.player.frame_changed.connect(self._show_frame)
        self.player.error.connect(self.message.setText)
        self.player.closed.connect(self._decoder_closed)
        self.preview.point_selected.connect(self._select_point)
        self.freeze.clicked.connect(self._toggle_frame)
        self.end_cm.valueChanged.connect(lambda _value: self._refresh())
        self.zoom.toggled.connect(self._render_frame)
        self.add_scale.clicked.connect(self._start_scale)
        self.undo.clicked.connect(self._undo)
        self.reset.clicked.connect(self._reset)
        self.save_button.clicked.connect(self._choose_save_path)
        self.close_button.clicked.connect(self.close)
        self._refresh()

    @staticmethod
    def _centimeters(low: float, high: float, value: float) -> QDoubleSpinBox:
        field = QDoubleSpinBox()
        field.setDecimals(1)
        field.setRange(low, high)
        field.setValue(value)
        field.setSuffix(" 厘米")
        return field

    def _show_frame(self, frame: VideoFrame) -> None:
        first = self._shown is None
        self._shown = frame
        if first:
            self._refresh()

    def _toggle_frame(self) -> None:
        if self._frozen is None and self._shown is not None:
            self._frozen = self._shown
            self.player.lock_frame(True)
        else:
            self._frozen = None
            self.player.lock_frame(False)
        self._reset()

    def _reset(self) -> None:
        self._geometry = None
        self._corners.clear()
        self._lines.clear()
        self._active_scale = self._far = None
        self._render_frame()
        self._refresh()

    def _render_frame(self, *_args) -> None:
        if self._shown is None:
            return
        _, frame = self._frozen if self._frozen is not None else self._shown
        self.preview.offset = (0, 0)
        if self._geometry is not None and self.zoom.isChecked():
            xs, ys = zip(*self._geometry.points)
            margin_y = max(20, round((max(ys) - min(ys)) / 2))
            left, top = max(0, int(min(xs)) - 35), max(0, int(min(ys)) - margin_y)
            right, bottom = int(max(xs)) + 36, int(max(ys)) + margin_y + 1
            self.preview.offset = (left, top)
            frame = frame[top:bottom, left:right]
        self.preview.set_frame(frame)

    def _start_scale(self) -> None:
        cm = self.scale_cm.value()
        if any(line.distance_cm == cm for line in self._lines):
            self._refresh("这条刻度线已经添加，可撤销后重新选点。")
            return
        self._active_scale = cm
        self._refresh()

    def _measurement(self, extra: MatScaleLine | None = None):
        geometry = self._geometry
        if geometry is None:
            return None
        if not self._lines and extra is None:
            return geometry
        start_far, start_near, end_near, end_far = geometry.points
        lines = [MatScaleLine(0, start_far, start_near), *self._lines]
        if extra is not None:
            lines.append(extra)
        lines.sort(key=lambda line: line.distance_cm)
        lines.append(MatScaleLine(geometry.reference_cm, end_far, end_near))
        return SegmentedMatCalibration(lines)

    def _select_point(self, x: float, y: float) -> None:
        if not self.preview.selectable:
            return
        point = x, y
        if len(self._corners) < 4:
            self._corners.append(point)
            if len(self._corners) == 4:
                try:
                    self._geometry = MatCalibration(self._corners, self.end_cm.value())
                except ValueError as error:
                    self._corners.pop()
                    self._refresh(str(error))
                    return
                self.scale_cm.setMaximum(self.end_cm.value() - 0.1)
                self._render_frame()
        elif self._active_scale is not None:
            if self._far is None:
                self._far = point
            else:
                line = MatScaleLine(self._active_scale, self._far, point)
                try:
                    self._measurement(line)
                except ValueError as error:
                    self._refresh(str(error))
                    return
                self._lines.append(line)
                self._active_scale = self._far = None
        self._refresh()

    def _undo(self) -> None:
        if self._far is not None:
            self._far = None
        elif self._active_scale is not None:
            self._active_scale = None
        elif self._lines:
            self._lines.pop()
        elif self._corners:
            self._corners.pop()
            self._geometry = None
            self._render_frame()
        self._refresh()

    def _instruction(self) -> str:
        if self._frozen is None:
            return "找到整块垫子清楚、无人遮挡的画面，然后锁定空垫帧。"
        if len(self._corners) < 4:
            end = f"{self.end_cm.value():g} 厘米线"
            steps = ("0 厘米线的远端", "0 厘米线的近端", f"{end}的近端", f"{end}的远端")
            return f"点击 {steps[len(self._corners)]}。以镜头位置区分远端和近端。"
        if self._active_scale is not None:
            side = "远端" if self._far is None else "近端"
            return f"点击 {self._active_scale:g} 厘米线的{side}。"
        if self._lines:
            values = "、".join(f"{line.distance_cm:g}" for line in self._lines)
            return f"已添加 {values} 厘米刻度线，可以继续添加或直接保存。"
        return "四点已标好。可以添加中间的印刷刻度线，或直接保存。"

    def _refresh(self, error: str = "") -> None:
        active = not (self._saving or self._closing)
        frozen = self._frozen is not None
        has_geometry = self._geometry is not None
        selecting_scale = self._active_scale is not None
        self.freeze.setEnabled(active and self._shown is not None)
        self.freeze.setText("换一帧" if frozen else "锁定空垫帧")
        self.end_cm.setEnabled(active and not self._corners)
        self.zoom.setEnabled(active and has_geometry)
        self.scale_cm.setEnabled(active and has_geometry and not selecting_scale)
        self.add_scale.setEnabled(self.scale_cm.isEnabled())
        self.undo.setEnabled(active and bool(self._corners))
        self.reset.setEnabled(active and bool(self._corners))
        self.save_button.setEnabled(active and has_geometry and not selecting_scale)
        self.close_button.setEnabled(not self._closing)
        self.preview.selectable = active and frozen and (not has_geometry or selecting_scale)
        self.preview.setCursor(Qt.CrossCursor if self.preview.selectable else Qt.ArrowCursor)
        self.preview.corners = tuple(self._corners)
        self.preview.lines = tuple(self._lines)
        self.preview.pending = self._far
        self.preview.update()
        message = self._instruction()
        if self._saving:
            message = "正在保存标定…"
        elif error:
            message = f"{error} {message}"
        self.message.setText(message)

    def _choose_save_path(self) -> None:
        default = self.directory / f"{self.video.stem}-跳远标定.json"
        selected, _ = QFileDialog.getSaveFileName(
            self,
            "保存跳远标定",
            str(default),
            "标定文件 (*.json)",
            options=QFileDialog.DontConfirmOverwrite,
        )
        if selected:
            path = Path(selected)
            self._save(
                path if path.suffix.lower() == ".json" else path.with_name(path.name + ".json")
            )

    def _save(self, path: Path) -> None:
        if not self.save_button.isEnabled() or self._frozen is None or self._geometry is None:
            return
        geometry, measurement = self._geometry, self._measurement()
        timestamp, frame = self._frozen
        self._saving = True
        self._refresh()

        def save():
            setup = JumpSetup.from_frame(frame, geometry, measurement, reference_time=timestamp)
            save_jump_setup(path, setup)

        def finished(_value, error):
            self._saving = False
            if error is None:
                self._saved_path = path
                self._begin_close()
            elif not self._closing:
                if isinstance(error, FileExistsError):
                    message = "该标定文件已存在，请换一个文件名。"
                elif isinstance(error, ValueError):
                    message = str(error)
                else:
                    message = "保存标定失败，请检查目录的写入权限。"
                self._refresh(message)

        self.player.jobs.submit(save, finished)

    def _begin_close(self) -> None:
        if not self._closing:
            self._closing = True
            self._refresh()
            self.player.close_video()

    def _decoder_closed(self) -> None:
        self._closed = True
        if self._saved_path is not None:
            self.saved.emit(self._saved_path)
            self.accept()
        else:
            super().reject()

    def closeEvent(self, event) -> None:
        if self._closed:
            super().closeEvent(event)
        else:
            event.ignore()
            self._begin_close()

    def reject(self) -> None:
        self._begin_close()
