"""独立录像稳定性测试页面，所有设备和文件操作由后台执行。"""

from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit

from PySide6.QtCore import QObject, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QFont, QImage
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from sport_vision.common.diagnostics import redact
from sport_vision.common.ui_text import status_name
from sport_vision.desktop.widgets import VideoPreview


class _Bridge(QObject):
    event = Signal(str, object)


class RecordingTestPanel(QWidget):
    closed = Signal()

    def __init__(self, host, controller_factory=None):
        super().__init__(host)
        self.host = host
        self._factory = controller_factory
        self.controller = None
        self.state = {}
        self._controller_closed = True
        self._starting = self._stopping = self._closing = False
        self._lock = Lock()
        self._frame = None
        self._inference_frame = None
        self._display_mode = None
        self._camera_connected = None
        self.bridge = _Bridge(self)
        self.bridge.event.connect(self._event)
        self._build()
        self.timer = QTimer(self)
        self.timer.setInterval(200)
        self.timer.timeout.connect(self._show_frame)
        self.timer.start()
        self._apply({"phase": "idle", "feedback": "循环播放素材并推理，直到停止。"})

    @property
    def busy(self):
        return bool(
            self._starting
            or self._stopping
            or self.state.get("running")
            or self.state.get("cleanup_pending")
            or self.state.get("phase") in {"connecting", "recording", "saving"}
        )

    def _build(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 20)
        header = QHBoxLayout()
        title = QLabel("录像测试")
        title.setFont(QFont("Microsoft YaHei UI", 21, QFont.Bold))
        self.device = QLabel()
        self.settings_button = QPushButton("设备设置")
        self.settings_button.clicked.connect(lambda: self.host.navigation.setCurrentRow(2))
        header.addWidget(title)
        header.addStretch()
        header.addWidget(self.device)
        header.addWidget(self.settings_button)
        layout.addLayout(header)
        previews = QHBoxLayout()
        self.camera_view = QWidget()
        camera_layout = QVBoxLayout(self.camera_view)
        camera_layout.setContentsMargins(0, 0, 0, 0)
        self.camera_title = QLabel("摄像头实时画面")
        self.preview = VideoPreview()
        camera_layout.addWidget(self.camera_title)
        camera_layout.addWidget(self.preview, 1)
        self.inference_view = QWidget()
        inference_layout = QVBoxLayout(self.inference_view)
        inference_layout.setContentsMargins(0, 0, 0, 0)
        self.inference_title = QLabel("录屏推理画面")
        inference_layout.addWidget(self.inference_title)
        self.inference_preview = VideoPreview()
        self.inference_preview.empty_text = "等待录屏推理画面"
        inference_layout.addWidget(self.inference_preview, 1)
        previews.addWidget(self.camera_view, 1)
        previews.addWidget(self.inference_view, 1)
        layout.addLayout(previews, 1)
        self.status = QLabel()
        self.status.setFont(QFont("Microsoft YaHei UI", 13, QFont.Bold))
        self.metrics = QLabel()
        self.metrics.setWordWrap(True)
        self.feedback = QLabel()
        self.feedback.setWordWrap(True)
        layout.addWidget(self.status)
        layout.addWidget(self.metrics)
        layout.addWidget(self.feedback)
        form = QFormLayout()
        self.mode = QComboBox()
        self.mode.addItem("仅录像", False)
        self.mode.addItem("录屏模型推理", "replay")
        self.mode.addItem("摄像头录像＋录屏推理", "combined")
        self.mode.addItem("现场流程压力测试", "formal")
        self.mode.setCurrentIndex(1)
        self.mode.setToolTip("录屏模型推理无需摄像头；组合模式同时录像并循环识别素材。")
        self.mode.currentIndexChanged.connect(self._mode_changed)
        form.addRow("测试模式", self.mode)
        inference_row = QHBoxLayout()
        self.inference_video = QLineEdit()
        self.inference_video.setPlaceholderText("选择录像或素材清单，按顺序循环至停止")
        self.choose_inference_video = QPushButton("选择素材")
        self.choose_inference_video.clicked.connect(self._choose_inference_video)
        inference_row.addWidget(self.inference_video, 1)
        inference_row.addWidget(self.choose_inference_video)
        form.addRow("推理素材", inference_row)
        self.inference_status = QLabel()
        self.inference_status.setWordWrap(True)
        layout.addWidget(self.inference_status)
        path_row = QHBoxLayout()
        self.directory = QLineEdit(str(self.host.data_dir / "recording-tests"))
        self.choose_directory = QPushButton("选择目录")
        self.choose_directory.clicked.connect(self._choose_directory)
        path_row.addWidget(self.directory, 1)
        path_row.addWidget(self.choose_directory)
        form.addRow("保存目录", path_row)
        self.segment_minutes = QSpinBox()
        self.segment_minutes.setRange(1, 60)
        self.segment_minutes.setValue(10)
        self.segment_minutes.setSuffix(" 分钟")
        form.addRow("每段时长", self.segment_minutes)
        self.segment_label = form.labelForField(self.segment_minutes)
        layout.addLayout(form)
        actions = QHBoxLayout()
        self.start_button = QPushButton("开始录像")
        self.start_button.setProperty("primary", True)
        self.stop_button = QPushButton("停止并保存")
        self.open_directory = QPushButton("打开目录")
        self.start_button.clicked.connect(self._start)
        self.stop_button.clicked.connect(self._stop)
        self.open_directory.clicked.connect(self._open_directory)
        for button in (self.start_button, self.stop_button, self.open_directory):
            actions.addWidget(button)
        actions.addStretch()
        layout.addLayout(actions)

    def showEvent(self, event):
        super().showEvent(event)
        if self._controller_closed and not self.host._closing:
            self._closing = False
            self.timer.start()
            self._apply({})
        if not self.busy:
            self._show_device()

    def _show_device(self):
        if self.mode.currentData() == "replay":
            self.device.setText("录屏回放 · 无需摄像头")
            return
        kind = self.host.source_kind.currentData()
        if kind == "usb":
            text = f"USB 摄像头 {self.host.usb_index.value()}"
        elif kind == "hikvision":
            text = f"海康摄像头 {self.host.host.text().strip()}"
        else:
            try:
                text = f"网络摄像头 {urlsplit(self.host.rtsp.text().strip()).hostname or ''}"
            except ValueError:
                text = "网络摄像头"
        self.device.setText(redact(text).strip())

    def load_settings(self):
        """异步设置只填入默认素材，不替换老师的编辑或正在运行的素材。"""
        if self.busy or self.inference_video.isModified():
            return
        path = self.host.settings.get("recording_test_inference_video") or ""
        self.inference_video.setText(str(path))
        label = self.host.settings.get("recording_test_inference_label") or "推理素材"
        self.inference_video.setToolTip(f"{redact(label)}\n按列表依次循环，直到停止。")

    def _start(self):
        if self.busy or self._closing or self.host._closing:
            return
        if not self.host.state.get("initialized") or self.host._controller_closed:
            self.feedback.setText("请等待客户端初始化完成。")
            return
        if self.host.jobs.busy:
            self.feedback.setText("请等待设备设置加载完成。")
            return
        if (
            self.host._attempt_id
            or self.host._connecting
            or self.host.state.get("source_open")
            or self.host.state.get("connected")
            or self.host.state.get("phase") == "connecting"
        ):
            self.feedback.setText("请先结束现场测试，并在设备与设置中断开摄像头。")
            return
        if any(panel.busy or panel.has_connections for panel in self.host.sync_panels):
            self.feedback.setText("请先结束同步测试并断开摄像头。")
            return
        try:
            source = None if self.mode.currentData() == "replay" else self.host._source()
            directory = self.directory.text().strip()
            if not directory:
                raise ValueError("请选择录像测试的保存目录。")
        except ValueError as error:
            self.feedback.setText(redact(error))
            return
        self._show_device()
        if self.controller is None or self._controller_closed:
            try:
                if self._factory is None:
                    from sport_vision.application.recording_test import RecordingTestController

                    self._factory = RecordingTestController
                self.controller = self._factory(self._receive, data_dir=self.host.data_dir)
            except Exception as error:
                self.controller = None
                self.feedback.setText(f"无法启动录像测试：{redact(error)}")
                return
            self._controller_closed = False
            self.host._recording_test_closed = False
        self._starting = True
        self.state = {}
        self._clear_previews()
        self._apply(
            {
                "phase": "connecting",
                "feedback": "正在加载录屏推理"
                if self.mode.currentData() == "replay"
                else "正在连接摄像头",
            }
        )
        self.controller.command(
            "start",
            source=source,
            directory=directory,
            segment_seconds=self.segment_minutes.value() * 60,
            device_name=self.device.text(),
            inference_enabled=bool(self.mode.currentData()),
            inference_video=self.inference_video.text().strip() or None,
            replay_only=self.mode.currentData() == "replay",
            formal_flow=self.mode.currentData() == "formal",
        )

    def _stop(self):
        if not self.busy or self._stopping or self.controller is None:
            return
        self._stopping = True
        self._apply({"phase": "saving", "feedback": "正在停止并保存录像"})
        self.controller.command("stop")

    def _receive(self, kind, value):
        if kind in {"frame", "inference_frame"}:
            with self._lock:
                if kind == "frame":
                    self._frame = value
                else:
                    self._inference_frame = value
        else:
            self.bridge.event.emit(kind, value)

    def _show_frame(self):
        with self._lock:
            frame, self._frame = self._frame, None
            inference, self._inference_frame = self._inference_frame, None
        combined = self.mode.currentData() in {"combined", "formal"}
        camera_blocked = combined and self.state.get("running") and self._camera_connected is False
        if frame is not None and not camera_blocked:
            self.preview.set_frame(frame)
        if inference is not None and combined:
            self.inference_preview.set_frame(inference)

    def _clear_previews(self):
        with self._lock:
            self._frame = self._inference_frame = None
        self.preview.image = QImage()
        self.inference_preview.image = QImage()
        self._camera_connected = None
        self.preview.update()
        self.inference_preview.update()

    def _event(self, kind, value):
        if kind == "state":
            self._apply(value)
        elif kind == "error":
            self.feedback.setText(redact(value))
        elif kind == "closed":
            self._controller_closed = True
            self._starting = self._stopping = False
            self._apply({"phase": "closed", "running": False, "cleanup_pending": False})
            self.closed.emit()

    def _apply(self, state):
        self.state.update(state)
        phase = self.state.get("phase", "idle")
        if phase not in {"idle", "connecting"} or self.state.get("running"):
            self._starting = False
        if not self.state.get("running") and phase in {"idle", "finished", "error", "closed"}:
            self._stopping = False
        running = self.busy
        self.start_button.setEnabled(not running and not self._closing)
        self.stop_button.setEnabled(
            running
            and not self.state.get("cleanup_pending")
            and not self._stopping
            and not self._closing
        )
        for widget in (self.directory, self.choose_directory, self.segment_minutes, self.mode):
            widget.setEnabled(not running and not self._closing)
        self.settings_button.setEnabled(not running and not self._closing)
        self._mode_changed()
        self.status.setText(status_name(phase))
        seconds = max(0, int(self.state.get("elapsed", 0) or 0))
        self.metrics.setText(
            f"运行 {seconds // 3600:02d}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"
            f" · 断流 {self.state.get('disconnects', 0)} 次"
            f" · 重连 {self.state.get('reconnects', 0)} 次"
            f" · 已保存 {self.state.get('saved_segments', 0)} 段"
            f" · 失败 {self.state.get('failed_segments', 0)} 段"
        )
        if self.mode.currentData() == "replay":
            self.metrics.setText(
                f"运行 {seconds // 3600:02d}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"
            )
        if "feedback" in state:
            self.feedback.setText(redact(state["feedback"]))
        if self.mode.currentData() in {"combined", "formal"} and self.state.get("running"):
            connected = self.state.get("camera_connected")
            if connected is not None:
                if not connected and self._camera_connected is not False:
                    with self._lock:
                        self._frame = None
                    self.preview.image = QImage()
                self._camera_connected = bool(connected)
                if not connected:
                    self.preview.empty_text = (
                        "摄像头已中断，正在重连"
                        if self.state.get("disconnects", 0)
                        else "摄像头连接中"
                    )
                    self.preview.update()
        inference = self.state.get("inference") or {}
        if inference and inference.get("enabled", True):
            backend = inference.get("device") or inference.get("backend") or "正在加载模型"
            backend = {"DmlExecutionProvider": "显卡", "CPUExecutionProvider": "CPU"}.get(
                backend, backend
            )
            self.inference_status.setText(
                f"模型：{backend} · 已推理 {inference.get('frames', 0)} 帧"
                f" · {inference.get('fps', 0):.1f} 帧/秒"
            )
            if self.mode.currentData() == "formal":
                rounds = inference.get("rounds_started", 0)
                round_label = f"第 {rounds} 轮" if rounds else "等待开测"
                count = inference.get("count")
                self.inference_status.setText(
                    f"模型：{backend} · 输入 {inference.get('input_fps', 0):.1f} 帧/秒"
                    f" · 完成推理 {inference.get('fps', 0):.1f} 帧/秒"
                    f" · 替换 {inference.get('skipped', 0)} 帧\n"
                    f"{round_label} · {status_name(inference.get('round_phase', 'idle'))}"
                    f" · 次数 {'—' if count is None else count}"
                    f" · 已完成 {inference.get('rounds_completed', 0)} 轮"
                )
            if inference.get("video_count", 0) > 1:
                self.inference_status.setText(
                    self.inference_status.text()
                    + f" · 素材 {inference.get('video_index', 0)}/{inference['video_count']}"
                    + f" · 已循环 {inference.get('loops', 0)} 轮"
                )
            if self.mode.currentData() == "formal":
                recording = status_name(inference.get("round_recording_status", "not_started"))
                record = status_name(inference.get("round_record_status", "not_started"))
                last_recording = inference.get("last_round_recording_status", "not_started")
                last_label = (
                    f" · 上轮录像：{status_name(last_recording)}"
                    if last_recording != "not_started"
                    else ""
                )
                self.inference_status.setText(
                    self.inference_status.text()
                    + f"\n本轮录像：{recording} · 本轮记录：{record}{last_label}"
                    + f" · 累计录像失败 {inference.get('round_video_errors', 0)} 轮"
                )
            if inference.get("error"):
                error = redact(inference["error"])
                self.inference_status.setText(
                    self.inference_status.text() + f"\n{error}"
                    if self.mode.currentData() == "formal"
                    else error
                )
            self.inference_status.setToolTip(
                redact(
                    "\n".join(
                        text
                        for text in (
                            inference.get("playlist_label", ""),
                            inference.get("video", ""),
                            f"压力记录：{inference['records_path']}"
                            if inference.get("records_path")
                            else "",
                            f"最近单轮录像错误：{inference['last_round_video_error']}"
                            if self.mode.currentData() == "formal"
                            and inference.get("last_round_video_error")
                            else "",
                        )
                        if text
                    )
                )
            )
        else:
            self.inference_status.clear()
        if hasattr(self.host, "controller"):
            self.host._apply_state({})

    def _choose_directory(self):
        path = QFileDialog.getExistingDirectory(self, "选择录像测试目录", self.directory.text())
        if path:
            self.directory.setText(path)

    def _mode_changed(self):
        enabled = bool(self.mode.currentData()) and not self.busy and not self._closing
        self.inference_video.setEnabled(enabled)
        self.choose_inference_video.setEnabled(enabled)
        replay = self.mode.currentData() == "replay"
        formal = self.mode.currentData() == "formal"
        combined = self.mode.currentData() in {"combined", "formal"}
        preview_interval = 33 if formal else 200
        if self.timer.interval() != preview_interval:
            self.timer.setInterval(preview_interval)
        if self._display_mode != self.mode.currentData():
            self._clear_previews()
            self._display_mode = self.mode.currentData()
        self.camera_title.setVisible(combined)
        self.inference_view.setVisible(combined)
        self.inference_title.setText("现场流程画面" if formal else "录屏推理画面")
        self.inference_preview.empty_text = "等待现场流程画面" if formal else "等待录屏推理画面"
        self.inference_preview.update()
        self.preview.setMinimumSize(280 if combined else 420, 240 if combined else 280)
        self.inference_preview.setMinimumSize(280, 240)
        self.preview.empty_text = "点击开始回放推理" if replay else "连接摄像头"
        self.preview.update()
        self.segment_minutes.setEnabled(not replay and not self.busy and not self._closing)
        self.segment_minutes.setVisible(not replay)
        self.segment_label.setVisible(not replay)
        self.settings_button.setEnabled(not replay and not self.busy and not self._closing)
        self.start_button.setText(
            "开始压力测试"
            if formal
            else "开始组合测试"
            if combined
            else "开始回放推理"
            if replay
            else "开始录像"
        )
        self.mode.setToolTip(
            "按素材原帧率送帧，自动准备、开测、结束和下一轮；压力记录独立保存，不写入学生成绩。"
            if formal
            else "录屏模型推理无需摄像头；组合模式同时录像并循环识别素材。"
        )
        if hasattr(self, "device") and not self.busy:
            self._show_device()

    def _choose_inference_video(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择推理素材",
            self.inference_video.text(),
            "推理素材 (*.json *.mp4 *.avi *.mkv)",
        )
        if path:
            self.inference_video.setText(path)
            self.inference_video.setModified(True)
            self.inference_video.setToolTip("按列表依次循环，直到停止。")

    def _open_directory(self):
        path = self.state.get("output_dir") or self.directory.text().strip()
        if path and not QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(path).resolve()))):
            self.feedback.setText("无法打开目录，请检查路径是否存在。")

    def shutdown(self):
        self._closing = True
        self.timer.stop()
        if self.controller is None or self._controller_closed:
            self.closed.emit()
            return
        self._apply({"feedback": "正在保存并关闭录像测试"})
        self.controller.close()
