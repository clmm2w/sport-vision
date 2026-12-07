"""立定跳远的离线录像分析和逐帧人工测距。"""

from pathlib import Path

from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from sport_vision.application.long_jump_review import (
    REVIEW_DIRECTORY,
    JumpReview,
    ManualContact,
    load_jump_review,
    manual_review,
    read_manual_contact,
    review_saved_setup,
)
from sport_vision.application.long_jump_setup import encode_measurement
from sport_vision.common.ui_text import status_name
from sport_vision.desktop.jobs import BackgroundJobs
from sport_vision.desktop.widgets import VideoPreview, video_rect
from sport_vision.media.playback import VideoFrame, VideoPlayback
from sport_vision.vision.long_jump_calibration import Point


_EVIDENCE = {
    "near_foot_only": "橙色十字标记近侧鞋底候选。",
    "unclear_landing": "触地时刻不清楚，请回看候选帧前后。",
    "landing_not_found": "请从起跳帧向后逐帧查找触地位置。",
    "calibration_changed": "垫面位置有变化，请重新标定。",
}
_CHECK_CONTACT = (
    "逐帧核对两脚触地、落地后前滑和向后撑地，再点选最靠近起跳线的触地点。看不清可跳过。"
)


class _LandingPreview(VideoPreview):
    point_selected = Signal(float, float)

    def __init__(self) -> None:
        super().__init__()
        self.empty_text = "选择一次跳跃查看录像"
        self.selectable = False
        self.offset = (0, 0)
        self.suggestion: Point | None = None
        self.selected: Point | None = None

    def display(self, frame, crop) -> None:
        self.offset = (0, 0)
        if crop is not None:
            left, top, right, bottom = crop
            self.offset = (left, top)
            frame = frame[top:bottom, left:right]
        self.set_frame(frame)

    def set_selectable(self, selectable: bool) -> None:
        self.selectable = selectable
        self.setCursor(Qt.CrossCursor if selectable else Qt.ArrowCursor)

    def mousePressEvent(self, event) -> None:
        if self.selectable and event.button() == Qt.LeftButton:
            point = self.image_point(event.position())
            if point is not None:
                x, y = self.offset
                self.point_selected.emit(point.x() + x, point.y() + y)
                return
        super().mousePressEvent(event)

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        if self.image.isNull() or (self.selected is None and self.suggestion is None):
            return
        area = video_rect(self.width(), self.height(), self.image.width(), self.image.height())
        with QPainter(self) as painter:
            painter.setRenderHint(QPainter.Antialiasing)
            painter.setClipRect(area)
            for point, color in ((self.suggestion, "#ffb357"), (self.selected, "#39dcc8")):
                if point is None:
                    continue
                x = area.x() + (point[0] - self.offset[0]) * area.width() / self.image.width()
                y = area.y() + (point[1] - self.offset[1]) * area.height() / self.image.height()
                painter.setPen(QPen(QColor(color), 2))
                painter.drawLine(QPointF(x - 7, y), QPointF(x + 7, y))
                painter.drawLine(QPointF(x, y - 7), QPointF(x, y + 7))


class LongJumpReviewDialog(QDialog):
    progress_reported = Signal(float)

    def __init__(self, parent: QWidget | None = None, *, output: Path = REVIEW_DIRECTORY) -> None:
        super().__init__(parent)
        self.setWindowTitle("立定跳远录像复核")
        self.resize(1100, 730)
        self.jobs = BackgroundJobs(self)
        self.output = Path(output)
        self.review: JumpReview | None = None
        self.contacts: list[ManualContact | None] = []
        self.frame: VideoFrame | None = None
        self.point: Point | None = None
        self._decoder: VideoPlayback | None = None
        self._calibration: QDialog | None = None
        self._busy = self._closing = self._closed = False

        self.video = QLineEdit()
        self.video.setReadOnly(True)
        self.video.setPlaceholderText("海康原始录像")
        self.setup = QLineEdit()
        self.setup.setReadOnly(True)
        self.setup.setPlaceholderText("已保存的机位标定")
        self.choose_video = QPushButton("选择录像…")
        self.choose_setup = QPushButton("选择标定…")
        self.new_setup = QPushButton("新建标定…")
        self.start = QPushButton("分析录像")
        self.resume = QPushButton("继续复核…")
        self.progress = QProgressBar()
        self.progress.hide()
        self.attempts = QListWidget()
        self.attempts.setMaximumWidth(220)
        self.preview = _LandingPreview()
        self.previous = QPushButton("上一帧")
        self.next = QPushButton("下一帧")
        self.takeoff = QPushButton("起跳帧")
        self.landing = QPushButton("复核帧")
        self.zoom = QPushButton("放大垫面")
        self.zoom.setCheckable(True)
        self.timestamp = QLabel("—")
        self.skip = QPushButton("跳过此跳")
        self.confirm = QPushButton("保存测距")
        close = QPushButton("关闭")
        self.evidence = QLabel()
        self.evidence.setWordWrap(True)
        self.message = QLabel()
        self.message.setWordWrap(True)
        self.directory = QLabel()
        self.directory.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.directory.setWordWrap(True)

        layout = QVBoxLayout(self)
        self._row(layout, self.video, self.choose_video)
        self._row(layout, self.setup, self.choose_setup, self.new_setup, self.start, self.resume)
        layout.addWidget(self.progress)
        review_area = QHBoxLayout()
        review_area.addWidget(self.attempts)
        review_area.addWidget(self.preview, 1)
        layout.addLayout(review_area, 1)
        self._row(
            layout, self.previous, self.next, self.takeoff, self.landing, self.zoom, self.timestamp
        )
        layout.addWidget(self.evidence)
        layout.addWidget(self.message)
        self._row(layout, self.directory, self.skip, self.confirm, close)
        # Enter should not submit a selection while the teacher is reviewing a frame.
        for button in self.findChildren(QPushButton):
            button.setAutoDefault(False)

        self.choose_video.clicked.connect(self._choose_video)
        self.choose_setup.clicked.connect(self._choose_setup)
        self.new_setup.clicked.connect(self._new_setup)
        self.start.clicked.connect(self._analyze)
        self.resume.clicked.connect(self._resume)
        self.attempts.currentRowChanged.connect(self._select_attempt)
        self.previous.clicked.connect(lambda: self._position(direction=-1))
        self.next.clicked.connect(lambda: self._position(direction=1))
        self.takeoff.clicked.connect(lambda: self._position(takeoff=True))
        self.landing.clicked.connect(self._position)
        self.zoom.toggled.connect(self._render)
        self.preview.point_selected.connect(self._select_point)
        self.skip.clicked.connect(self._skip)
        self.confirm.clicked.connect(self._confirm)
        close.clicked.connect(self.close)
        self.progress_reported.connect(self._show_progress, Qt.QueuedConnection)
        self._update_controls()

    @staticmethod
    def _row(layout, *widgets) -> None:
        row = QHBoxLayout()
        for widget in widgets:
            row.addWidget(widget, int(isinstance(widget, (QLineEdit, QLabel))))
        layout.addLayout(row)

    def _choose_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择海康原始录像",
            self.video.text() or str(self.output.parent / "recording-tests"),
            "录像文件 (*.mp4 *.mkv *.avi *.mov);;所有文件 (*)",
        )
        if path:
            self.video.setText(path)
            self._update_controls()

    def _choose_setup(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "选择跳远标定", self.setup.text() or str(self.output.parent), "标定文件 (*.json)"
        )
        if path:
            self.setup.setText(path)
            self._update_controls()

    def _new_setup(self) -> None:
        if not self.new_setup.isEnabled():
            return
        from sport_vision.desktop.long_jump_calibration import JumpCalibrationDialog

        child = JumpCalibrationDialog(Path(self.video.text()), self, directory=self.output.parent)
        self._calibration = child
        child.saved.connect(self._setup_saved)
        child.finished.connect(self._setup_closed)
        self._update_controls()
        child.open()

    def _setup_saved(self, path: Path) -> None:
        self.setup.setText(str(path))

    def _setup_closed(self) -> None:
        self._calibration.deleteLater()
        self._calibration = None
        if self._closing:
            self._close_worker()
        else:
            self._update_controls()

    def _run(self, work, done, message="") -> None:
        self._busy = True
        if message:
            self.message.setText(message)
        self._update_controls()

        def finished(value, error):
            self._busy = False
            if not self._closing:
                done(value, error)
                self._update_controls()

        self.jobs.submit(work, finished)

    def _analyze(self) -> None:
        if self._busy or not (self.video.text() and self.setup.text()):
            return
        video, setup = Path(self.video.text()), Path(self.setup.text())
        self.progress.setValue(0)
        self.progress.show()

        def analyze():
            review = review_saved_setup(
                video, setup, progress=self.progress_reported.emit, output=self.output
            )
            return review, [read_manual_contact(review, item) for item in review.items]

        self._run(analyze, self._load_finished, "正在分析录像…")

    def _show_progress(self, value: float) -> None:
        if not self._closing:
            self.progress.setValue(round(100 * value))

    def _resume(self) -> None:
        if self._busy:
            return
        path = QFileDialog.getExistingDirectory(
            self,
            "选择要继续复核的目录",
            str(self.review.directory if self.review else self.output),
        )
        if not path:
            return

        def load():
            review = load_jump_review(Path(path))
            return review, [read_manual_contact(review, item) for item in review.items]

        self._run(load, self._load_finished, "正在读取复核记录…")

    @staticmethod
    def _error(error: Exception, fallback: str) -> str:
        return str(error) if isinstance(error, ValueError) and str(error) else fallback

    def _load_finished(self, value, error) -> None:
        self.progress.hide()
        if error:
            self.message.setText(self._error(error, "无法读取录像或复核记录，请检查所选文件。"))
            return
        self.review, self.contacts = value
        self.video.setText(str(self.review.video))
        self.directory.setText(str(self.review.directory))
        self.attempts.blockSignals(True)
        self.attempts.clear()
        for row in range(len(self.contacts)):
            self.attempts.addItem(self._attempt_label(row))
        self.attempts.blockSignals(False)
        if self.contacts:
            first = next((row for row, contact in enumerate(self.contacts) if contact is None), 0)
            self.attempts.setCurrentRow(first)
        else:
            self._select_attempt(-1)
            self.message.setText("录像中没有找到可复核的跳跃。")

    def _attempt_label(self, row: int) -> str:
        contact = self.contacts[row]
        state = status_name("review" if contact is None else "confirmed")
        distance = "" if contact is None else f"　{contact.distance_cm:.1f} 厘米"
        return f"第 {self.review.items[row].index} 跳　{state}{distance}"

    def _show_evidence(self, row: int) -> None:
        item, contact = self.review.items[row], self.contacts[row]
        if contact is not None:
            info = f"人工测距 {contact.distance_cm:.1f} 厘米，选点时刻 {contact.time:.3f} 秒。"
        else:
            info = _EVIDENCE.get(item.evidence, "")
            if item.evidence != "calibration_changed":
                info = f"{info} {_CHECK_CONTACT}".strip()
        self.evidence.setText(info)

    def _select_attempt(self, row: int) -> None:
        self.frame = self.point = None
        self.preview.image = QImage()
        self.preview.selected = self.preview.suggestion = None
        self.preview.update()
        self.timestamp.setText("—")
        self.message.clear()
        if row < 0:
            self.evidence.clear()
            self._update_controls()
            return
        self._show_evidence(row)
        self._position()

    def _position(self, *, direction: int = 0, takeoff: bool = False) -> None:
        row = self.attempts.currentRow()
        if self._busy or self.review is None or row < 0:
            return
        item, contact = self.review.items[row], self.contacts[row]
        video = self.review.video
        target = item.review_time if contact is None else contact.time
        if takeoff:
            target = item.takeoff_time
        if direction and self.frame is None:
            return
        self.point = None
        self.preview.selected = None
        self.preview.update()

        def decode():
            if self._decoder is None or self._decoder.path != video:
                decoder = VideoPlayback(video)
                if self._decoder is not None:
                    self._decoder.close()
                self._decoder = decoder
            if direction < 0:
                return self._decoder.previous_frame()
            if direction > 0:
                return self._decoder.next_frame()
            return self._decoder.seek(target)

        self.message.clear()
        self._run(decode, self._positioned)

    def _positioned(self, frame, error) -> None:
        if error:
            self.message.setText(self._error(error, "读取录像画面失败。"))
        elif frame is None:
            self.message.setText("已到录像边界。")
        else:
            self.frame = frame
            self.timestamp.setText(f"{frame[0]:.3f} 秒")
            self._render()

    def _render(self) -> None:
        if self.frame is None:
            return
        row = self.attempts.currentRow()
        item, contact = self.review.items[row], self.contacts[row]
        self.preview.suggestion = (
            item.suggestion
            if contact is None and abs(self.frame[0] - item.review_time) < 1e-5
            else None
        )
        self.preview.selected = self.point
        if contact is not None and abs(self.frame[0] - contact.time) < 1e-5:
            self.preview.selected = contact.point
        image = self.frame[1]
        crop = None
        if self.zoom.isChecked():
            lines = encode_measurement(self.review.measurement)
            xs, ys = zip(*(point for line in lines for point in (line["far"], line["near"])))
            h, w = image.shape[:2]
            crop = (
                max(0, int(min(xs) - 0.03 * w)),
                max(0, int(min(ys) - 0.10 * h)),
                min(w, int(max(xs) + 0.03 * w)),
                min(h, int(max(ys) + 0.05 * h)),
            )
            if crop[2] <= crop[0] or crop[3] <= crop[1]:
                crop = None
        self.preview.display(image, crop)

    def _select_point(self, x: float, y: float) -> None:
        if self.preview.selectable:
            self.point = (x, y)
            self.preview.selected = self.point
            self.preview.update()
            self._update_controls()

    def _skip(self) -> None:
        row = self.attempts.currentRow()
        self.point = None
        self.preview.selected = None
        self.preview.update()
        for next_row in (*range(row + 1, len(self.contacts)), *range(row)):
            if self.contacts[next_row] is None:
                self.attempts.setCurrentRow(next_row)
                return
        self.message.setText("此跳仍需复核。")
        self._update_controls()

    def _confirm(self) -> None:
        row = self.attempts.currentRow()
        if not self.confirm.isEnabled():
            return
        review = self.review
        item, position, point = review.items[row], self.frame[0], self.point

        def saved(distance, error):
            if error:
                self.message.setText(self._error(error, "保存测距失败，请重试。"))
                return
            self.contacts[row] = ManualContact(position, point, distance)
            self.attempts.item(row).setText(self._attempt_label(row))
            self._show_evidence(row)
            self._render()
            self.message.setText("人工测距已保存。")

        self._run(lambda: manual_review(review, item, position, point), saved, "正在保存测距…")

    def _update_controls(self) -> None:
        ready = not self._busy and not self._closing and self._calibration is None
        row = self.attempts.currentRow()
        attempt = ready and 0 <= row < len(self.contacts)
        pending = attempt and self.contacts[row] is None
        has_frame = attempt and self.frame is not None
        measurable = pending and self.review.items[row].evidence != "calibration_changed"
        for widget in (self.choose_video, self.choose_setup, self.resume, self.attempts):
            widget.setEnabled(ready)
        self.start.setEnabled(ready and bool(self.video.text()) and bool(self.setup.text()))
        self.new_setup.setEnabled(ready and bool(self.video.text()))
        self.skip.setEnabled(pending)
        for widget in (self.takeoff, self.landing):
            widget.setEnabled(attempt)
        for widget in (self.previous, self.next, self.zoom):
            widget.setEnabled(has_frame)
        self.preview.set_selectable(has_frame and measurable)
        self.confirm.setEnabled(has_frame and measurable and self.point is not None)

    def closeEvent(self, event) -> None:
        if self._closed:
            return super().closeEvent(event)
        event.ignore()
        if self._closing:
            return
        self._closing = True
        self.message.setText("正在完成后台任务并关闭复核窗口…")
        self._update_controls()
        if self._calibration is not None:
            self._calibration.close()
        else:
            self._close_worker()

    def _close_worker(self) -> None:
        def close_decoder():
            if self._decoder is not None:
                self._decoder.close()

        def closed(_value, _error):
            self.jobs.shutdown()
            self._closed = True
            self.close()

        self.jobs.submit(close_decoder, closed)

    def reject(self) -> None:
        if self._closed:
            super().reject()
        else:
            self.close()
