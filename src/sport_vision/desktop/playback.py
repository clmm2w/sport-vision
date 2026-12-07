"""按视频时间戳调度的后台播放器。"""

import time
from pathlib import Path

from PySide6.QtCore import QTimer, Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from sport_vision.desktop.jobs import BackgroundJobs
from sport_vision.desktop.widgets import VideoPreview


class PlaybackWidget(QWidget):
    error = Signal(str)
    closed = Signal()
    frame_changed = Signal(object)

    def __init__(
        self, path: str, parent: QWidget | None = None, *, preview: VideoPreview | None = None
    ) -> None:
        super().__init__(parent)
        self.jobs = BackgroundJobs(self)
        self.decoder = None
        self.pending = None
        self.position = 0.0
        self.duration = 0.0
        self.playing = False
        self.closing = False
        self.busy = False
        self.frame_locked = False
        self.anchor_pts = 0.0
        self.anchor_time = 0.0
        self.preview = preview if preview is not None else VideoPreview()
        self.play_button = QPushButton("播放")
        self.previous_button = QPushButton("上一帧")
        self.next_button = QPushButton("下一帧")
        self.rate = QComboBox()
        self.rate.addItems(["正常速度", "半速"])
        self.progress = QSlider(Qt.Horizontal)
        self.progress.setRange(0, 1000)
        self.time_label = QLabel("00:00 / 00:00")
        controls = QHBoxLayout()
        for widget in (
            self.previous_button,
            self.play_button,
            self.next_button,
            self.rate,
            self.time_label,
        ):
            controls.addWidget(widget)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.preview, 1)
        layout.addWidget(self.progress)
        layout.addLayout(controls)
        self.play_button.clicked.connect(self.toggle_play)
        self.previous_button.clicked.connect(lambda: self.step(-1))
        self.next_button.clicked.connect(lambda: self.step(1))
        self.progress.sliderPressed.connect(self.pause)
        self.progress.sliderReleased.connect(self.seek)
        self.rate.currentIndexChanged.connect(self._reset_anchor)
        self.timer = QTimer(self)
        self.timer.setInterval(15)
        self.timer.timeout.connect(self._tick)
        self.timer.start()
        self._set_controls(False)

        def open_video():
            from sport_vision.media.playback import VideoPlayback

            self.decoder = VideoPlayback(Path(path))
            return self.decoder.metadata, self.decoder.seek(0.0)

        self.busy = True
        self.jobs.submit(open_video, self._opened)

    def _set_controls(self, enabled: bool) -> None:
        for widget in (
            self.play_button,
            self.previous_button,
            self.next_button,
            self.rate,
            self.progress,
        ):
            widget.setEnabled(enabled)

    def _opened(self, value, error) -> None:
        self.busy = False
        if error:
            self.error.emit("无法打开录像，请检查文件是否存在或已完整保存。")
            return
        metadata, frame = value
        self.duration = float(metadata.get("duration") or 0)
        if frame is not None:
            self._show(frame)
        self._set_controls(not self.closing and not self.frame_locked)

    def _show(self, item) -> None:
        if self.frame_locked or self.closing:
            return
        self.position, frame = item
        self.preview.set_frame(frame)
        if not self.progress.isSliderDown():
            self.progress.setValue(round(self.position / max(self.duration, 0.001) * 1000))
        self.time_label.setText(f"{self._time(self.position)} / {self._time(self.duration)}")
        self.frame_changed.emit(item)

    @staticmethod
    def _time(value: float) -> str:
        seconds = max(0, int(value))
        return f"{seconds // 60:02d}:{seconds % 60:02d}"

    def _reset_anchor(self, *_args) -> None:
        self.anchor_pts = self.position
        self.anchor_time = time.monotonic()

    def toggle_play(self) -> None:
        if self.playing:
            self.pause()
        elif self.decoder is not None and not (self.closing or self.busy or self.frame_locked):
            self.playing = True
            self.play_button.setText("暂停")
            self._reset_anchor()

    def pause(self) -> None:
        self.playing = False
        self.play_button.setText("播放")

    def lock_frame(self, locked: bool) -> None:
        """固定当前显示的画面，忽略未返回的跳转结果。"""
        self.frame_locked = locked
        self.pause()
        self._set_controls(not locked and not self.closing and self.decoder is not None)

    def _tick(self) -> None:
        if not self.playing or self.closing:
            return
        if self.pending is not None:
            rate = 0.5 if self.rate.currentIndex() else 1.0
            target = self.anchor_time + (self.pending[0] - self.anchor_pts) / rate
            if time.monotonic() < target:
                return
            self._show(self.pending)
            self.pending = None
        if not self.busy:
            self.busy = True
            self.jobs.submit(self.decoder.next_frame, self._decoded)

    def _decoded(self, value, error) -> None:
        self.busy = False
        if error:
            self.pause()
            self.error.emit("录像读取失败，请尝试重新打开。")
        elif value is None:
            self.pause()
        else:
            self.pending = value

    def step(self, direction: int) -> None:
        self.pause()
        self.pending = None
        if self.busy or self.decoder is None or self.closing or self.frame_locked:
            return
        self.busy = True
        position = self.position

        def step_frame():
            # 播放器可能已预读下一帧，逐帧操作必须从屏幕上当前帧出发。
            self.decoder.seek(position)
            return self.decoder.previous_frame() if direction < 0 else self.decoder.next_frame()

        self.jobs.submit(step_frame, self._positioned)

    def seek(self) -> None:
        self.pause()
        self.pending = None
        if self.decoder is None or self.closing or self.frame_locked:
            return
        target = self.duration * self.progress.value() / 1000
        self.busy = True
        self.jobs.submit(lambda: self.decoder.seek(target), self._positioned)

    def _positioned(self, value, error) -> None:
        self.busy = False
        self.pending = None
        if error:
            self.error.emit("无法定位录像，请重新打开。")
        elif value is not None and not self.closing:
            self._show(value)

    def close_video(self) -> None:
        if self.closing:
            return
        self.closing = True
        self.pause()
        self.timer.stop()
        self._set_controls(False)

        def close_decoder():
            if self.decoder is not None:
                self.decoder.close()

        def finished(_value, _error):
            self.jobs.shutdown()
            self.closed.emit()

        self.jobs.submit(close_decoder, finished)


class PlaybackDialog(QDialog):
    def __init__(self, path: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("录像回看")
        self.resize(1000, 700)
        self.player = PlaybackWidget(path, self)
        self.message = QLabel()
        self.message.setWordWrap(True)
        self.player.error.connect(self.message.setText)
        self.finished_closing = False
        self.player.closed.connect(self._closed)
        layout = QVBoxLayout(self)
        layout.addWidget(self.player, 1)
        layout.addWidget(self.message)

    def _closed(self) -> None:
        self.finished_closing = True
        self.close()

    def closeEvent(self, event) -> None:
        if self.finished_closing:
            return super().closeEvent(event)
        event.ignore()
        self.player.close_video()

    def reject(self) -> None:
        self.close()
