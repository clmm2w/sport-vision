"""单机位测试、记录复核及设备设置。"""

import hashlib
import shutil
import threading
import uuid
from pathlib import Path
from time import monotonic
from urllib.parse import urlsplit

from PySide6.QtCore import QDate, QObject, QTimer, Qt, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDateEdit,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from sport_vision.common import ui_text
from sport_vision.common.paths import CLIENT_DIR
from sport_vision.application.diagnostics import redact
from sport_vision.desktop.jobs import BackgroundJobs
from sport_vision.desktop.playback import PlaybackDialog
from sport_vision.desktop.widgets import VideoPreview

EXERCISES = tuple((name, code) for code, name in ui_text.EXERCISE_NAMES.items())
ACTIVE_PHASES = {"prep", "waiting", "awaiting_bar", "confirming", "running", "saving"}


class _Bridge(QObject):
    event = Signal(str, object)


def _label(text: str = "") -> QLabel:
    label = QLabel(text)
    label.setWordWrap(True)
    return label


def _status(value) -> str:
    return ui_text.status_name(str(value or "none"))


def _rope_color_name(hue: int) -> str:
    for upper, name in (
        (10, "红色"),
        (22, "橙色"),
        (35, "黄色"),
        (85, "绿色"),
        (105, "青色"),
        (135, "蓝色"),
        (155, "紫色"),
        (170, "粉色"),
    ):
        if hue < upper:
            return name
    return "红色"


class ReviewDialog(QDialog):
    """仅收集人工意见，保存由外部后台任务完成。"""

    def __init__(self, record: dict, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.record = record
        self.setWindowTitle("确认测试结果")
        self.resize(480, 480)
        self.count = QSpinBox()
        self.count.setRange(-1, 9999)
        self.count.setSpecialValueText("未开测")
        original = record.get("confirmed_count")
        if original is None:
            original = record.get("count")
        self.count.setValue(-1 if original is None else int(original))
        self.decision = QComboBox()
        self.decision.addItem("确认成绩", "confirmed")
        self.decision.addItem("需要重测", "retake")
        if record.get("count") is None:
            self.decision.setCurrentIndex(1)
        self.note = QTextEdit()
        self.note.setPlaceholderText("修改次数时填写原因")
        self.note.setMaximumHeight(100)
        self.message = _label()
        history = QTextEdit()
        history.setReadOnly(True)
        entries = []
        for entry in record.get("history", []):
            count = entry.get("count", entry.get("confirmed_count"))
            entries.append(
                f"{entry.get('created_at', entry.get('reviewed_at', ''))}  "
                f"{_status(entry.get('decision', 'confirmed'))}  "
                f"{'未开测' if count is None else str(count) + ' 次'}\n"
                f"{entry.get('note', '')}"
            )
        history.setPlainText("\n\n".join(entries) or "暂无复核记录")
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Save).setText("保存")
        buttons.button(QDialogButtonBox.Cancel).setText("取消")
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        form = QFormLayout()
        form.addRow(
            "机器次数", _label("未开测" if record.get("count") is None else f"{record['count']} 次")
        )
        if reasons := record.get("review_reasons"):
            form.addRow("复核提示", _label("\n".join(reasons)))
        form.addRow("人工次数", self.count)
        form.addRow("复核结论", self.decision)
        form.addRow("原因", self.note)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self.message)
        layout.addWidget(_label("复核历史"))
        layout.addWidget(history, 1)
        layout.addWidget(buttons)

    def _accept(self) -> None:
        count = self.count.value() if self.count.value() >= 0 else None
        if self.decision.currentData() == "confirmed" and (
            count is None or self.record.get("count") is None
        ):
            self.message.setText("未正式开测的记录请标记为需要重测。")
            return
        if count != self.record.get("count") and not self.note.toPlainText().strip():
            self.message.setText("修改次数需要填写原因。")
            return
        self.accept()

    def values(self) -> dict:
        return {
            "count": self.count.value() if self.count.value() >= 0 else None,
            "note": self.note.toPlainText().strip(),
            "decision": self.decision.currentData(),
        }


class StationWindow(QMainWindow):
    def __init__(
        self,
        data_dir: Path | None = None,
        controller_factory=None,
        recording_test_factory=None,
    ) -> None:
        super().__init__()
        self.data_dir = Path(data_dir or CLIENT_DIR)
        self.settings: dict = {"devices": [], "bar_lines": {}, "pullup_regions": {}}
        self.state: dict = {}
        self.current_device_key = ""
        self.current_device_name = ""
        self.retry_of: str | None = None
        self.records: list[dict] = []
        self._disposition = False
        self._attempt_id = None
        self._closing = False
        self._connecting = False
        self._controller_closed = False
        self._controller_close_requested = False
        self._recording_test_closed = True
        self._close_ack = False
        self._close_error = False
        self._last_error = ""
        self._calibration_draft: dict[str, list[float]] = {}
        self._pending_calibration = None
        self._password_context = None
        self._latest_frame = None
        self._frame_lock = threading.Lock()
        self.bridge = _Bridge(self)
        self.bridge.event.connect(self._event)
        self.jobs = BackgroundJobs(self)
        self.setFont(QFont("Microsoft YaHei UI", 10))
        self.setWindowTitle("体育视觉")
        self.resize(1280, 820)
        self.setMinimumSize(980, 650)
        self._build()
        if controller_factory is None:
            from sport_vision.application.controller import StationController

            controller_factory = StationController
        self.controller = controller_factory(self._receive, data_dir=self.data_dir)
        from sport_vision.desktop.quad import QuadPanel

        self.quad = QuadPanel(self)
        self.dual = QuadPanel(self, lanes=(0, 2))
        self.sync_panels = (self.quad, self.dual)
        self._quad_closed = False
        self._dual_closed = False
        self.quad.closed.connect(self._quad_finished_close)
        self.quad.close_rejected.connect(self._quad_close_rejected)
        self.dual.closed.connect(self._dual_finished_close)
        self.dual.close_rejected.connect(self._dual_close_rejected)
        self.pages.addWidget(self.quad)
        self.navigation.addItem("四人同步")
        self.pages.addWidget(self.dual)
        self.navigation.addItem("两人同步")
        from sport_vision.desktop.recording_test import RecordingTestPanel

        self.recording_test = RecordingTestPanel(self, recording_test_factory)
        self.recording_test.closed.connect(self._recording_test_finished_close)
        self.pages.addWidget(self.recording_test)
        self.navigation.addItem("录像测试")
        self.pages.addWidget(self._long_jump_page())
        self.navigation.addItem("立定跳远")
        self.frame_timer = QTimer(self)
        self.frame_timer.setInterval(33)
        self.frame_timer.timeout.connect(self._show_latest_frame)
        self.frame_timer.start()
        self.close_timer = QTimer(self)
        self.close_timer.setInterval(100)
        self.close_timer.timeout.connect(self._finish_close)
        self.jobs.submit(self._load_settings, self._settings_loaded)
        self._apply_state({"phase": "idle", "connected": False})

    def _build(self) -> None:
        root = QWidget()
        layout = QHBoxLayout(root)
        layout.setContentsMargins(0, 0, 0, 0)
        self.navigation = QListWidget()
        self.navigation.addItems(["现场测试", "测试记录", "设备与设置"])
        self.navigation.setFixedWidth(156)
        self.navigation.setSpacing(6)
        self.pages = QStackedWidget()
        self.pages.addWidget(self._test_page())
        self.pages.addWidget(self._records_page())
        self.pages.addWidget(self._settings_page())
        self.navigation.currentRowChanged.connect(self._navigate)
        self.navigation.setCurrentRow(0)
        layout.addWidget(self.navigation)
        layout.addWidget(self.pages, 1)
        self.setCentralWidget(root)
        self.setStyleSheet("""
            QMainWindow, QWidget { background: #f4f7fb; color: #1b3045; }
            QLineEdit, QComboBox, QSpinBox, QDateEdit, QTextEdit, QTableWidget {
                background: white; border: 1px solid #d6e0ea; border-radius: 6px;
                padding: 7px; selection-background-color: #d4ebf9;
            }
            QPushButton { background: white; border: 1px solid #cbd8e5; border-radius: 7px;
                padding: 10px 16px; min-height: 22px; }
            QPushButton:hover { background: #e6f0f8; }
            QPushButton:disabled { color: #9caaba; background: #eef2f6; }
            QPushButton[primary="true"] { background: #116e96; color: white; border: 0; }
            QPushButton[primary="true"]:disabled { background: #a7c2cf; }
            QListWidget { background: #e7eef5; border: 0; padding: 20px 8px; outline: 0; }
            QListWidget::item { padding: 16px 8px; border-radius: 7px; }
            QListWidget::item:selected { background: white; color: #116e96; }
            QHeaderView::section { background: #e7eef5; border: 0; padding: 10px; }
            QCheckBox { padding: 5px; }
        """)

    def _test_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(20, 20, 20, 20)
        header = QHBoxLayout()
        title = QLabel("现场测试")
        title.setFont(QFont("Microsoft YaHei UI", 21, QFont.Bold))
        self.device_summary = _label("尚未连接")
        self.quick_connect = QPushButton("连接设备")
        self.quick_connect.clicked.connect(lambda: self.navigation.setCurrentRow(2))
        header.addWidget(title)
        header.addStretch()
        header.addWidget(self.device_summary)
        header.addWidget(self.quick_connect)
        layout.addLayout(header)
        from sport_vision.desktop.single_roster import SingleRosterPanel

        self.single_roster = SingleRosterPanel(self)
        layout.addWidget(self.single_roster)
        body = QHBoxLayout()
        video_column = QVBoxLayout()
        self.preview = VideoPreview()
        self.preview.line_selected.connect(self._set_bar)
        self.preview.region_selected.connect(self._set_test_region)
        video_column.addWidget(self.preview, 1)
        self.feedback = _label("请连接摄像头。")
        self.feedback.setMinimumHeight(54)
        video_column.addWidget(self.feedback)
        bar_controls = QHBoxLayout()
        self.mark_bar = QPushButton("标记横杠")
        self.mark_region = QPushButton("框选测试区")
        self.confirm_bar = QPushButton("确认横杠和测试区")
        self.mark_bar.clicked.connect(lambda: self._toggle_calibration("bar"))
        self.mark_region.clicked.connect(lambda: self._toggle_calibration("region"))
        self.confirm_bar.clicked.connect(self._confirm_bar)
        bar_controls.addWidget(self.mark_bar)
        bar_controls.addWidget(self.mark_region)
        bar_controls.addWidget(self.confirm_bar)
        bar_controls.addStretch()
        video_column.addLayout(bar_controls)

        self.rope_controls = QWidget()
        rope_controls = QHBoxLayout(self.rope_controls)
        rope_controls.setContentsMargins(0, 0, 0, 0)
        self.rope_facing = QComboBox()
        self.rope_facing.addItem("自动识别", None)
        self.rope_facing.addItem("朝画面右侧", "right")
        self.rope_facing.addItem("朝画面左侧", "left")
        self.rope_color = QComboBox()
        self.rope_color.addItem("自动识别", None)
        for name, hue in (("绿色", 60), ("红色", 0), ("蓝色", 120)):
            self.rope_color.addItem(name, hue)
        for text, field, longest_result in (
            ("测试者朝向", self.rope_facing, "自动：朝画面右侧"),
            ("绳色", self.rope_color, "自动：绿色"),
        ):
            # 为识别结果文字、控件内边距和下拉箭头预留宽度。
            field.setMinimumWidth(field.fontMetrics().horizontalAdvance(longest_result) + 40)
            field.currentIndexChanged.connect(self._rope_setup_changed)
            label = QLabel(text)
            label.setBuddy(field)
            rope_controls.addWidget(label)
            rope_controls.addWidget(field)
        rope_controls.addStretch()
        self.rope_controls.hide()
        video_column.addWidget(self.rope_controls)
        body.addLayout(video_column, 1)

        side = QVBoxLayout()
        form = QFormLayout()
        self.exercise = QComboBox()
        for text, code in EXERCISES:
            self.exercise.addItem(text, code)
        self.exercise.currentIndexChanged.connect(self._exercise_changed)
        self.student_id = QLineEdit()
        self.student_name = QLineEdit()
        self.student_id.setPlaceholderText("可留空")
        self.student_name.setPlaceholderText("可留空")
        form.addRow("项目", self.exercise)
        form.addRow("学生编号", self.student_id)
        form.addRow("姓名", self.student_name)
        side.addLayout(form)
        self.count_label = QLabel("—")
        self.count_label.setAlignment(Qt.AlignCenter)
        self.count_label.setFont(QFont("Microsoft YaHei UI", 80, QFont.Bold))
        self.count_label.setStyleSheet("color: #116e96")
        side.addWidget(self.count_label)
        self.timer_label = QLabel("00:00")
        self.timer_label.setAlignment(Qt.AlignCenter)
        self.timer_label.setFont(QFont("Microsoft YaHei UI", 27))
        side.addWidget(self.timer_label)
        self.phase_label = _label()
        self.record_label = _label()
        self.recording_label = _label()
        for label in (self.phase_label, self.record_label, self.recording_label):
            side.addWidget(label)
        self.prepare_button = QPushButton("准备本轮")
        self.prepare_button.setProperty("primary", True)
        self.stop_button = QPushButton("结束本轮")
        self.confirm_button = QPushButton("确认结果")
        self.defer_button = QPushButton("稍后复核")
        self.next_button = QPushButton("下一位")
        self.save_retry = QPushButton("重试保存")
        self.prepare_button.clicked.connect(self._prepare)
        self.stop_button.clicked.connect(self._stop)
        self.confirm_button.clicked.connect(self._review_current)
        self.defer_button.clicked.connect(self._defer)
        self.next_button.clicked.connect(self._next)
        self.save_retry.clicked.connect(lambda: self.controller.command("retry_save"))
        side.addWidget(self.prepare_button)
        actions = QGridLayout()
        actions.addWidget(self.stop_button, 0, 0)
        actions.addWidget(self.confirm_button, 0, 1)
        actions.addWidget(self.defer_button, 1, 0)
        actions.addWidget(self.next_button, 1, 1)
        actions.addWidget(self.save_retry, 2, 0, 1, 2)
        side.addLayout(actions)
        side.addStretch()
        side_widget = QWidget()
        side_widget.setLayout(side)
        side_widget.setFixedWidth(280)
        body.addWidget(side_widget)
        layout.addLayout(body, 1)
        return page

    def _records_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(20, 20, 20, 20)
        title = QLabel("测试记录")
        title.setFont(QFont("Microsoft YaHei UI", 21, QFont.Bold))
        layout.addWidget(title)
        filters = QHBoxLayout()
        self.date_from = QDateEdit(QDate.currentDate().addDays(-30))
        self.date_to = QDateEdit(QDate.currentDate())
        for edit in (self.date_from, self.date_to):
            edit.setCalendarPopup(True)
            edit.setDisplayFormat("yyyy-MM-dd")
        self.record_exercise = QComboBox()
        self.record_exercise.addItem("全部项目", "")
        for name, code in EXERCISES:
            self.record_exercise.addItem(name, code)
        self.record_class = QComboBox()
        self.record_class.addItem("全部班级", "")
        self.record_query = QLineEdit()
        self.record_query.setPlaceholderText("学生编号、姓名或组编号")
        self.query_button = QPushButton("查询")
        self.export_button = QPushButton("导出 CSV")
        self.query_button.clicked.connect(self._query_records)
        self.record_query.returnPressed.connect(self._query_records)
        self.export_button.clicked.connect(self._export)
        for widget in (
            self.date_from,
            QLabel("至"),
            self.date_to,
            self.record_exercise,
            self.record_class,
            self.record_query,
            self.query_button,
            self.export_button,
        ):
            filters.addWidget(widget)
        layout.addLayout(filters)
        self.table = QTableWidget(0, 11)
        self.table.setHorizontalHeaderLabels(
            [
                "时间",
                "学生编号",
                "姓名",
                "项目",
                "机器次数",
                "人工次数",
                "测试状态",
                "复核状态",
                "组编号",
                "机位",
                "班级",
            ]
        )
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.itemDoubleClicked.connect(lambda *_: self._review_selected())
        layout.addWidget(self.table, 1)
        buttons = QHBoxLayout()
        self.play_record = QPushButton("回看录像")
        self.review_record = QPushButton("复核成绩")
        self.retake_record = QPushButton("重新测试")
        self.play_record.clicked.connect(self._play_selected)
        self.review_record.clicked.connect(self._review_selected)
        self.retake_record.clicked.connect(self._retake)
        for button in (self.play_record, self.review_record, self.retake_record):
            buttons.addWidget(button)
        buttons.addStretch()
        layout.addLayout(buttons)
        self.record_message = _label()
        layout.addWidget(self.record_message)
        return page

    def _settings_page(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(28, 20, 40, 20)
        title = QLabel("设备与设置")
        title.setFont(QFont("Microsoft YaHei UI", 21, QFont.Bold))
        layout.addWidget(title)
        self.device_form = QWidget()
        form = QFormLayout(self.device_form)
        self.devices = QComboBox()
        self.devices.addItem("新设备", "")
        self.devices.currentIndexChanged.connect(self._device_selected)
        self.source_kind = QComboBox()
        self.source_kind.addItem("海康摄像头", "hikvision")
        self.source_kind.addItem("USB 摄像头", "usb")
        self.source_kind.addItem("通用 RTSP", "rtsp")
        self.source_kind.currentIndexChanged.connect(self._source_kind_changed)
        self.host = QLineEdit()
        self.username = QLineEdit("admin")
        self.password = QLineEdit()
        self.password.setEchoMode(QLineEdit.Password)
        self.show_password = QCheckBox("显示密码")
        self.show_password.toggled.connect(
            lambda visible: self.password.setEchoMode(
                QLineEdit.Normal if visible else QLineEdit.Password
            )
        )
        password_row = QWidget()
        password_layout = QHBoxLayout(password_row)
        password_layout.setContentsMargins(0, 0, 0, 0)
        password_layout.addWidget(self.password, 1)
        password_layout.addWidget(self.show_password)
        self.remember_password = QCheckBox("记住密码")
        self.host.editingFinished.connect(self._prefill_password)
        self.username.editingFinished.connect(self._prefill_password)
        self.usb_index = QSpinBox()
        self.usb_index.setRange(0, 32)
        self.rtsp = QLineEdit()
        self.rtsp.setEchoMode(QLineEdit.Password)
        self.rtsp.setPlaceholderText("rtsp://…")
        form.addRow("常用设备", self.devices)
        form.addRow("来源", self.source_kind)
        self.source_rows = []
        for label, widget, kind in (
            ("摄像头 IP", self.host, "hikvision"),
            ("账号", self.username, "hikvision"),
            ("密码", password_row, "hikvision"),
            ("", self.remember_password, "hikvision"),
            ("设备编号", self.usb_index, "usb"),
            ("视频地址", self.rtsp, "rtsp"),
        ):
            label_widget = QLabel(label)
            form.addRow(label_widget, widget)
            self.source_rows.append((label_widget, widget, kind))
        self.advanced = QCheckBox("高级选项")
        self.advanced_panel = QWidget()
        advanced_form = QFormLayout(self.advanced_panel)
        self.port = QSpinBox()
        self.port.setRange(1, 65535)
        self.port.setValue(554)
        self.port.editingFinished.connect(self._prefill_password)
        self.channel = QSpinBox()
        self.channel.setRange(1, 999)
        self.stream = QComboBox()
        self.stream.addItems(["主码流", "子码流"])
        advanced_form.addRow("端口", self.port)
        advanced_form.addRow("通道", self.channel)
        advanced_form.addRow("视频流", self.stream)
        self.advanced.toggled.connect(self.advanced_panel.setVisible)
        form.addRow(self.advanced)
        form.addRow(self.advanced_panel)
        self.advanced_panel.hide()
        actions = QHBoxLayout()
        self.connect_button = QPushButton("连接 / 重新连接")
        self.connect_button.setProperty("primary", True)
        self.save_device = QPushButton("保存常用设备")
        self.disconnect_button = QPushButton("断开")
        self.connect_button.clicked.connect(self._connect)
        self.save_device.clicked.connect(self._save_device)
        self.disconnect_button.clicked.connect(lambda: self.controller.command("disconnect"))
        for button in (self.connect_button, self.save_device, self.disconnect_button):
            actions.addWidget(button)
        form.addRow(actions)
        layout.addWidget(self.device_form)
        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        layout.addWidget(line)
        options = QFormLayout()
        self.speech_enabled = QCheckBox("语音播报")
        self.speech_enabled.setChecked(True)
        self.recording_enabled = QCheckBox("自动录像")
        self.recording_enabled.setChecked(True)
        self.speech_test = QPushButton("测试语音")
        self.speech_test.clicked.connect(lambda: self.controller.command("test_speech"))
        self.speech_enabled.toggled.connect(self._save_preferences)
        self.recording_enabled.toggled.connect(self._save_preferences)
        options.addRow(self.speech_enabled, self.speech_test)
        options.addRow(self.recording_enabled)
        path_row = QHBoxLayout()
        self.recording_dir = QLineEdit(str(self.data_dir / "attempts"))
        self.recording_dir.editingFinished.connect(self._save_preferences)
        self.choose_dir = QPushButton("选择目录")
        self.choose_dir.clicked.connect(self._choose_dir)
        path_row.addWidget(self.recording_dir, 1)
        path_row.addWidget(self.choose_dir)
        options.addRow("录像目录", path_row)
        self.disk_space = _label()
        options.addRow("可用空间", self.disk_space)
        layout.addLayout(options)
        self.settings_message = _label()
        layout.addWidget(self.settings_message)
        layout.addStretch()
        scroll.setWidget(page)
        self._source_kind_changed()
        return scroll

    def _receive(self, kind: str, payload) -> None:
        if kind == "frame":
            with self._frame_lock:
                self._latest_frame = payload
        else:
            self.bridge.event.emit(kind, payload)

    def _show_latest_frame(self) -> None:
        with self._frame_lock:
            frame, self._latest_frame = self._latest_frame, None
        if frame is not None:
            self.preview.set_frame(frame)

    def _event(self, kind: str, payload) -> None:
        if kind == "state":
            self._apply_state(payload)
        elif kind == "error":
            self._connecting = False
            if self._pending_calibration is not None:
                self._clear_calibration_draft()
                self._apply_state({})
            self._last_error = redact(payload)
            self.feedback.setText(self._last_error)
            self.settings_message.setText(self._last_error)
            if self._closing:
                self._close_error = True
        elif kind == "command_done":
            self.single_roster.command_done(payload)
        elif kind == "closed":
            self._controller_closed = True
            if not self._closing:
                self._closing = True
                self.centralWidget().setEnabled(False)
                message = self._last_error or "测试后台已退出，请重新启动客户端。"
                self.feedback.setText(message)
                QMessageBox.critical(self, "客户端无法运行", message)
                for panel in self.sync_panels:
                    panel.shutdown()
                self.recording_test.shutdown()
                self.close_timer.start()
            self._finish_close()

    def _apply_state(self, state: dict) -> None:
        previous_context = self._calibration_context()
        previous_exercise = self.exercise.currentData()
        was_connected = self.state.get("connected")
        if (
            state.get("phase") in {"connecting", "ready", "error", "closed"}
            or state.get("source_open")
            or state.get("connected")
        ):
            self._connecting = False
        self.state.update(state)
        if state.get("exercise") in {code for _name, code in EXERCISES}:
            self.exercise.blockSignals(True)
            self.exercise.setCurrentIndex(self.exercise.findData(state["exercise"]))
            self.exercise.blockSignals(False)
        if (
            previous_context != self._calibration_context()
            or previous_exercise != self.exercise.currentData()
            or (was_connected and not self.state.get("connected"))
        ):
            self._clear_calibration_draft()
        if self._closing and state.get("closing"):
            self._close_ack = True
        elif (
            self._closing
            and state.get("closing") is False
            and (self._close_ack or self._close_error)
        ):
            self._closing = False
            self._controller_close_requested = False
            self._close_ack = self._close_error = False
            self.close_timer.stop()
            self.centralWidget().setEnabled(True)
        if self._pending_calibration is not None:
            context, line, region = self._pending_calibration
            if (
                context == self._calibration_context()
                and state.get("bar_line") == line
                and state.get("test_region") == region
            ):
                key = self._bar_key()
                self.settings.setdefault("bar_lines", {})[key] = line
                self.settings.setdefault("pullup_regions", {})[key] = region
                self._clear_calibration_draft()
                self._save_settings()
        phase = self.state.get("phase", "idle")
        attempt = self.state.get("attempt") or {}
        attempt_id = attempt.get("attempt_id")
        if attempt_id:
            self.student_id.setText(str(attempt.get("student_id", "")))
            self.student_name.setText(str(attempt.get("student_name", "")))
        if attempt_id != self._attempt_id:
            self._attempt_id = attempt_id
            self._disposition = False
        active = phase in ACTIVE_PHASES
        group_locked = any(
            panel.busy or panel.has_connections for panel in getattr(self, "sync_panels", ())
        )
        recording_locked = self._recording_test_busy()
        locked = (
            active
            or self._connecting
            or phase == "connecting"
            or bool(attempt_id)
            or group_locked
            or recording_locked
        )
        if locked and self.preview.calibrating:
            self._cancel_calibration()
        connected = bool(self.state.get("connected"))
        finished = bool(attempt_id) and phase in {"finished", "error"}
        for widget in (
            self.student_id,
            self.student_name,
            self.exercise,
            self.device_form,
            self.recording_enabled,
            self.speech_enabled,
            self.recording_dir,
            self.choose_dir,
        ):
            widget.setEnabled(not locked and not self._closing)
        rope_setup = self.state.get("jump_rope_setup")
        if "jump_rope_setup" in state:
            self._show_rope_setup(rope_setup)
        for field in (self.rope_facing, self.rope_color):
            field.setEnabled(
                not self._closing and (not locked or bool(rope_setup and rope_setup["editable"]))
            )
        self.prepare_button.setEnabled(
            connected
            and not active
            and not attempt_id
            and bool(self.state.get("model_ready"))
            and not self.state.get("bar_required")
            and not self.preview.calibrating
            and not self._calibration_draft
            and self._pending_calibration is None
            and not self._closing
            and not group_locked
            and not recording_locked
        )
        self.stop_button.setEnabled(phase in ACTIVE_PHASES - {"saving"} and not self._closing)
        self.confirm_button.setEnabled(
            finished and self.state.get("record_status") == "saved" and not self._closing
        )
        self.defer_button.setEnabled(self.confirm_button.isEnabled())
        self.next_button.setEnabled(
            bool(self.state.get("can_next")) and self._disposition and not self._closing
        )
        self.save_retry.setVisible(self.state.get("record_status") == "failed")
        count = self.state.get("count")
        self.count_label.setText("—" if count is None else str(count))
        remaining = self.state.get("remaining")
        seconds = remaining if remaining is not None else self.state.get("elapsed", 0)
        seconds = max(0, int(seconds or 0))
        self.timer_label.setText(f"{seconds // 60:02d}:{seconds % 60:02d}")
        self.phase_label.setText(f"测试：{_status(phase)}")
        self.record_label.setText(
            f"记录：{_status(self.state.get('record_status', 'not_started'))}"
        )
        self.recording_label.setText(
            f"录像：{_status(self.state.get('recording_status', 'not_started'))}"
        )
        if "feedback" in state:
            self.feedback.setText(redact(state["feedback"]))
        self.device_summary.setText(self.current_device_name if connected else "尚未连接")
        pullup = self.exercise.currentData() == "pullup"
        self.rope_controls.setVisible(self.exercise.currentData() == "jump_rope")
        self.mark_bar.setVisible(pullup)
        self.mark_region.setVisible(pullup)
        line, region = self._calibration_pair()
        self.confirm_bar.setVisible(pullup and bool(line and region))
        can_calibrate = connected and not locked and self._pending_calibration is None
        self.mark_bar.setEnabled(can_calibrate)
        self.mark_region.setEnabled(can_calibrate)
        self.confirm_bar.setEnabled(
            can_calibrate and not self.preview.calibrating and bool(self.state.get("bar_required"))
        )
        self.preview.bar_line = line if connected and pullup and not self._connecting else None
        self.preview.test_region = region if connected and pullup and not self._connecting else None
        self.preview.update()
        if self.preview.calibration_mode == "bar":
            self.feedback.setText("依次点击横杠上沿的两端。")
        elif self.preview.calibration_mode == "region":
            self.feedback.setText("拖动鼠标框出测试区，包含横杠、考生站立及落地区域。")
        elif connected and pullup and self.state.get("bar_required"):
            if line and not region:
                self.feedback.setText("请核对横杠标线，再框选测试区。")
            elif region and not line:
                self.feedback.setText("请标记横杠上沿。")
        self.quick_connect.setEnabled(not locked)
        self.speech_test.setEnabled(not locked)
        self.retake_record.setEnabled(not active and not attempt_id)
        self.single_roster.on_state()

    def _navigate(self, index: int) -> None:
        self.pages.setCurrentIndex(index)
        if index == 1:
            self._load_record_classes()
            self._query_records()
        elif index == 0 and hasattr(self, "single_roster") and hasattr(self, "quad"):
            self.single_roster.refresh(assign=not self.state.get("attempt"))

    def _exercise_changed(self) -> None:
        if hasattr(self, "controller"):
            self.controller.command("set_exercise", exercise=self.exercise.currentData())
        if hasattr(self, "mark_bar"):
            self._clear_calibration_draft()
            self._apply_state({"exercise": self.exercise.currentData()})
        if hasattr(self, "quad") and self.single_roster.class_id:
            self.single_roster.refresh(assign=True)

    def _active_sync_panel(self):
        return next(
            (panel for panel in self.sync_panels if panel.busy or panel.has_connections), None
        )

    def _rope_setup_changed(self) -> None:
        setup = self.state.get("jump_rope_setup")
        if setup and setup["editable"]:
            self.controller.command(
                "configure_jump_rope",
                facing=self.rope_facing.currentData(),
                rope_hue=self.rope_color.currentData(),
            )

    def _show_rope_setup(self, setup: dict | None) -> None:
        setup = setup or {}
        facing = setup.get("detected_facing")
        hue = setup.get("detected_rope_hue")
        facing_result = {"left": "朝画面左侧", "right": "朝画面右侧"}.get(facing)
        color_result = _rope_color_name(hue) if hue is not None else None
        for field, key, detected in (
            (self.rope_facing, "facing", facing_result),
            (self.rope_color, "rope_hue", color_result),
        ):
            blocked = field.blockSignals(True)
            field.setItemText(0, f"自动：{detected}" if detected else "自动识别")
            if key in setup:
                value = setup[key]
                field.setCurrentIndex(0 if value is None else field.findData(value))
            field.blockSignals(blocked)

    def _recording_test_busy(self) -> bool:
        panel = getattr(self, "recording_test", None)
        return bool(panel and panel.busy)

    def _prepare(self) -> None:
        if self._recording_test_busy():
            self.feedback.setText("请先停止录像测试并等待保存完成。")
            return
        panel = self._active_sync_panel()
        if panel:
            self.feedback.setText(f"请先结束{panel.mode_name}并断开摄像头。")
            return
        roster = self.single_roster
        if roster.busy or roster.advancing or (roster.class_id and not roster.student):
            self.feedback.setText("请等待名单加载完成，并确认本班当前项目仍有待测学生。")
            return
        self._cancel_calibration()
        self._disposition = False
        setup = {}
        if self.exercise.currentData() == "jump_rope":
            setup = dict(
                jump_rope_facing=self.rope_facing.currentData(),
                jump_rope_hue=self.rope_color.currentData(),
            )
        self.controller.command(
            "prepare",
            student_id=self.student_id.text().strip(),
            student_name=self.student_name.text().strip(),
            retry_of=self.retry_of,
            recording_enabled=self.recording_enabled.isChecked(),
            speech_enabled=self.speech_enabled.isChecked(),
            recording_dir=self.recording_dir.text().strip() or None,
            **({"class_id": roster.class_id} if roster.class_id else {}),
            **setup,
        )

    def _next(self) -> None:
        if self.single_roster.class_id:
            if not self.state.get("can_next") or not self._disposition or self.single_roster.busy:
                return
            self.single_roster.begin_next()
            self._disposition = False
            self.controller.command("next", command_token="single_class_next")
            return
        self.controller.command("next")
        self.student_id.clear()
        self.student_name.clear()
        self.retry_of = None
        self._disposition = False
        self.student_id.setFocus()

    def _stop(self) -> None:
        if self.exercise.currentData() == "jump_rope":
            self.controller.command("stop", cutoff=monotonic())
        else:
            self.controller.command("stop")

    def _defer(self) -> None:
        self._disposition = True
        self._apply_state({})

    def _load_settings(self):
        from sport_vision.storage.client_settings import ClientSettings

        path = self.data_dir / "settings.json"
        result = ClientSettings(path).load()
        if not path.exists():
            result["recording_dir"] = str(self.data_dir / "attempts")
        return result

    def _settings_loaded(self, value, error) -> None:
        if error:
            self.settings_message.setText("设置读取失败，已使用默认设置。")
            return
        self.settings.update(value or {})
        self.speech_enabled.blockSignals(True)
        self.recording_enabled.blockSignals(True)
        self.speech_enabled.setChecked(self.settings.get("speech_enabled", True))
        self.recording_enabled.setChecked(self.settings.get("recording_enabled", True))
        self.speech_enabled.blockSignals(False)
        self.recording_enabled.blockSignals(False)
        self.recording_dir.setText(
            str(self.settings.get("recording_dir") or self.data_dir / "attempts")
        )
        self._refresh_devices()
        self._update_disk_space()
        for panel in self.sync_panels:
            panel.load_settings()
        self.single_roster.load_settings()
        self.recording_test.load_settings()

    def _refresh_devices(self) -> None:
        self.devices.blockSignals(True)
        self.devices.clear()
        self.devices.addItem("新设备", "")
        for device in self.settings.get("devices", []):
            self.devices.addItem(device.get("name", "摄像头"), device.get("id", ""))
        index = self.devices.findData(self.settings.get("last_device_id", ""))
        self.devices.setCurrentIndex(max(0, index))
        self.devices.blockSignals(False)
        self._device_selected()

    def _device_selected(self) -> None:
        selected = self.devices.currentData()
        device = next(
            (item for item in self.settings.get("devices", []) if item.get("id") == selected), None
        )
        if device is None:
            device = self.settings.get("last_connection")
        if not device:
            return
        self.source_kind.setCurrentIndex(max(0, self.source_kind.findData(device.get("kind"))))
        self.host.setText(device.get("host", ""))
        self.username.setText(device.get("username", "admin"))
        self.port.setValue(int(device.get("port", 554)))
        self.channel.setValue(int(device.get("channel", 1)))
        self.stream.setCurrentIndex(int(bool(device.get("substream"))))
        self.usb_index.setValue(int(device.get("usb_index", 0)))
        self._prefill_password()

    def _source_kind_changed(self) -> None:
        kind = self.source_kind.currentData()
        for label, widget, expected in self.source_rows:
            label.setVisible(kind == expected)
            widget.setVisible(kind == expected)
        self.advanced.setVisible(kind == "hikvision")
        self.advanced_panel.setVisible(kind == "hikvision" and self.advanced.isChecked())

    def _prefill_password(self) -> None:
        if self.source_kind.currentData() != "hikvision" or not self.host.text().strip():
            return
        host, port, username = self.host.text().strip(), self.port.value(), self.username.text()
        identity = (host, port, username)
        if self._password_context != identity:
            self._password_context = identity
            self.password.clear()
        elif self.password.text():
            return
        original_password = self.password.text()

        def load():
            from sport_vision.camera.camera_credentials import load_prefill_password

            return load_prefill_password(host, port, username)

        def loaded(value, error):
            if (host, port, username) != (
                self.host.text().strip(),
                self.port.value(),
                self.username.text(),
            ):
                return
            if self.password.text() != original_password:
                return
            if error:
                self.settings_message.setText("无法读取已保存的密码，请手动输入。")
            else:
                self.password.setText(value or "")

        self.jobs.submit(load, loaded)

    def _device_values(self) -> dict:
        return {
            "kind": self.source_kind.currentData(),
            "host": self.host.text().strip(),
            "username": self.username.text().strip(),
            "port": self.port.value(),
            "channel": self.channel.value(),
            "substream": bool(self.stream.currentIndex()),
            "usb_index": self.usb_index.value(),
        }

    def _source(self):
        kind = self.source_kind.currentData()
        if kind == "hikvision":
            from sport_vision.camera.camera_source import hikvision_url

            return hikvision_url(
                self.host.text(),
                self.port.value(),
                self.username.text().strip(),
                self.password.text(),
                self.channel.value(),
                substream=bool(self.stream.currentIndex()),
            )
        if kind == "usb":
            return self.usb_index.value()
        value = self.rtsp.text().strip()
        parsed = urlsplit(value)
        if parsed.scheme.lower() not in {"rtsp", "rtsps"} or not parsed.hostname:
            raise ValueError("请填写有效的 RTSP 视频地址。")
        try:
            if parsed.port is not None and not 1 <= parsed.port <= 65535:
                raise ValueError()
        except ValueError:
            raise ValueError("请填写有效的 RTSP 端口（1–65535）。") from None
        return value

    def _connect(self) -> None:
        if self._recording_test_busy():
            self.settings_message.setText("请先停止录像测试并等待保存完成。")
            return
        if self._connecting:
            return
        panel = self._active_sync_panel()
        if panel:
            cameras = "四路" if panel is self.quad else "两路"
            self.settings_message.setText(f"请先在{panel.mode_name}页面断开{cameras}摄像头。")
            return
        try:
            source = self._source()
        except ValueError as error:
            self.settings_message.setText(str(error))
            return
        values = self._device_values()
        identity = (
            f"hikvision:{values['host']}:{values['port']}:{values['channel']}:"
            f"{int(values['substream'])}"
        )
        if values["kind"] == "usb":
            identity = f"usb:{source}"
        elif values["kind"] == "rtsp":
            parsed = urlsplit(source)
            identity = f"rtsp:{parsed.hostname}:{parsed.port}:{parsed.path}"
        self.current_device_key = hashlib.sha256(identity.encode()).hexdigest()[:24]
        self.current_device_name = (
            self.devices.currentText()
            if self.devices.currentData()
            else (
                {"hikvision": "海康摄像头", "usb": "USB 摄像头", "rtsp": "网络摄像头"}[
                    values["kind"]
                ]
            )
        )
        self._clear_calibration_draft()
        self._connecting = True
        self._apply_state({})
        self.controller.command(
            "connect",
            source=source,
            device_name=self.current_device_name,
            device_key=self.current_device_key,
            exercise=self.exercise.currentData(),
            speech_enabled=self.speech_enabled.isChecked(),
        )
        if self.remember_password.isChecked() and values["kind"] == "hikvision":
            password = self.password.text()

            def save_password():
                from sport_vision.camera.camera_credentials import save_camera_password

                save_camera_password(values["host"], password, values["port"], values["username"])

            self.jobs.submit(save_password, self._password_saved)
        self.settings["last_device_id"] = self.devices.currentData() or ""
        self.settings["last_connection"] = values
        self._save_settings()
        self.navigation.setCurrentRow(0)

    def _password_saved(self, _value, error) -> None:
        if error:
            self.settings_message.setText("密码保存失败，请检查 Windows 凭据管理器。")

    def _save_device(self) -> None:
        name, accepted = QInputDialog.getText(
            self, "保存常用设备", "机位名称", text=self.current_device_name or "海康机位"
        )
        if not accepted or not name.strip():
            return
        device = self._device_values()
        device["id"] = self.devices.currentData() or uuid.uuid4().hex
        device["name"] = name.strip()
        devices = [
            item for item in self.settings.get("devices", []) if item.get("id") != device["id"]
        ]
        devices.append(device)
        self.settings["devices"] = devices
        self.settings["last_device_id"] = device["id"]
        self._save_settings()
        self._refresh_devices()

    def _save_preferences(self, *_args) -> None:
        if not hasattr(self, "recording_dir"):
            return
        self.settings.update(
            speech_enabled=self.speech_enabled.isChecked(),
            recording_enabled=self.recording_enabled.isChecked(),
            recording_dir=self.recording_dir.text().strip(),
        )
        self._save_settings()
        self._update_disk_space()

    def _save_settings(self) -> None:
        import copy

        snapshot = copy.deepcopy(self.settings)

        def save():
            from sport_vision.storage.client_settings import ClientSettings

            ClientSettings(self.data_dir / "settings.json").save(snapshot)

        self.jobs.submit(
            save,
            lambda _value, error: self.settings_message.setText(
                "设置保存失败，请检查目录权限。" if error else ""
            ),
        )

    def _choose_dir(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "选择录像目录", self.recording_dir.text())
        if path:
            self.recording_dir.setText(path)
            self._save_preferences()

    def _update_disk_space(self) -> None:
        path = Path(self.recording_dir.text().strip() or self.data_dir)

        def free_space():
            existing = path
            while not existing.exists() and existing != existing.parent:
                existing = existing.parent
            return shutil.disk_usage(existing).free / 1024**3

        self.jobs.submit(
            free_space,
            lambda value, error: self.disk_space.setText(
                "暂时无法读取" if error else f"{value:.1f} GB"
            ),
        )

    def _bar_key(self) -> str:
        device, _, width, height = self._calibration_context()
        return f"{device}:{width}x{height}"

    def _calibration_context(self) -> tuple:
        return (
            self.current_device_key,
            self.state.get("stream_id"),
            self.state.get("width", 0),
            self.state.get("height", 0),
        )

    def _calibration_pair(self) -> tuple[list[float] | None, list[float] | None]:
        key = self._bar_key()
        line = (
            self._calibration_draft.get("bar_line")
            or self.state.get("bar_line")
            or self.settings.get("bar_lines", {}).get(key)
        )
        region = (
            self._calibration_draft.get("test_region")
            or self.state.get("test_region")
            or self.settings.get("pullup_regions", {}).get(key)
        )
        return line, region

    def _cancel_calibration(self) -> None:
        self.preview.cancel_calibration()
        self.mark_bar.setText("标记横杠")
        self.mark_region.setText("框选测试区")

    def _clear_calibration_draft(self) -> None:
        self._cancel_calibration()
        self._calibration_draft.clear()
        self._pending_calibration = None

    def _toggle_calibration(self, mode: str) -> None:
        if self.preview.calibration_mode == mode:
            self._cancel_calibration()
        else:
            _, _, width, height = self._calibration_context()
            if (self.preview.image.width(), self.preview.image.height()) != (width, height):
                self.feedback.setText("请等待摄像头画面。")
                return
            self._cancel_calibration()
            self.preview.start_calibration(mode)
            if mode == "bar":
                self.mark_bar.setText("取消标记")
            else:
                self.mark_region.setText("取消框选")
        self._apply_state({})

    def _set_bar(self, line: list) -> None:
        if line[0] > line[2]:
            line = [line[2], line[3], line[0], line[1]]
        self._calibration_draft["bar_line"] = line
        self._confirm_bar()

    def _set_test_region(self, region: list) -> None:
        self._calibration_draft["test_region"] = region
        self._confirm_bar()

    def _confirm_bar(self) -> None:
        self._cancel_calibration()
        line, region = self._calibration_pair()
        if line and region:
            context = self._calibration_context()
            self._pending_calibration = (context, line, region)
            self.controller.command("set_bar", line=line, region=region, frame_context=context)
        self._apply_state({})

    def _filters(self) -> dict:
        filters = {
            "date_from": self.date_from.date().toString("yyyy-MM-dd"),
            "date_to": self.date_to.date().toString("yyyy-MM-dd"),
            "exercise": self.record_exercise.currentData(),
            "query": self.record_query.text().strip(),
        }
        if self.record_class.currentData():
            filters["class_id"] = self.record_class.currentData()
        return filters

    def _load_record_classes(self) -> None:
        def load():
            from sport_vision.storage.class_roster import ClassRoster

            return ClassRoster(self.data_dir / "records.sqlite3").list_classes()

        def loaded(classes, error):
            if error:
                self.record_message.setText("读取班级列表失败，请重新打开测试记录。")
                return
            selected = self.record_class.currentData()
            self.record_class.clear()
            self.record_class.addItem("全部班级", "")
            for roster in classes:
                self.record_class.addItem(roster["class_name"], roster["class_id"])
            self.record_class.setCurrentIndex(max(0, self.record_class.findData(selected)))

        self.jobs.submit(load, loaded)

    def _records_call(self, method: str, *args, **kwargs):
        from sport_vision.storage.client_records import ClientRecords

        store = ClientRecords(self.data_dir / "records.sqlite3")
        try:
            return getattr(store, method)(*args, **kwargs)
        finally:
            close = getattr(store, "close", None)
            if close:
                close()

    def _query_records(self) -> None:
        if self.date_from.date() > self.date_to.date():
            self.record_message.setText("开始日期不能晚于结束日期。")
            return
        filters = self._filters()
        self.query_button.setEnabled(False)
        self.jobs.submit(
            lambda: self._records_call("list_attempts", **filters), self._records_loaded
        )

    def _records_loaded(self, value, error) -> None:
        self.query_button.setEnabled(True)
        if error:
            self.record_message.setText("读取测试记录失败，请检查保存目录。")
            return
        self.records = value or []
        self.table.setRowCount(len(self.records))
        for row, record in enumerate(self.records):
            values = [
                str(record.get("created_at", ""))[:19].replace("T", " "),
                record.get("student_id", ""),
                record.get("student_name", ""),
                ui_text.exercise_name(record.get("exercise", "")),
                "—" if record.get("count") is None else str(record["count"]),
                "—" if record.get("confirmed_count") is None else str(record["confirmed_count"]),
                _status(record.get("end_reason") or record.get("phase")),
                _status(record.get("review_status", "pending")),
                record.get("group_id") or "",
                record.get("station_id") or "",
                record.get("class_name") or "",
            ]
            for column, text in enumerate(values):
                item = QTableWidgetItem(str(text))
                item.setToolTip(str(text))
                self.table.setItem(row, column, item)
        self.record_message.setText(f"{len(self.records)} 条记录")

    def _selected_record(self) -> dict | None:
        row = self.table.currentRow()
        if 0 <= row < len(self.records):
            return self.records[row]
        self.record_message.setText("请先选择一条测试记录。")
        return None

    def _play_selected(self) -> None:
        record = self._selected_record()
        if record is None:
            return
        path = record.get("video_path")
        if not path:
            self.record_message.setText("本轮没有可回看的录像。")
            return
        dialog = PlaybackDialog(str(path), self)
        dialog.exec()
        dialog.deleteLater()

    def _long_jump_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(24, 24, 24, 24)
        button = QPushButton("打开跳远录像复核")
        button.setProperty("primary", True)
        button.clicked.connect(self._open_long_jump)
        self.long_jump_message = _label()
        self.long_jump_message.hide()
        layout.addWidget(button, alignment=Qt.AlignLeft)
        layout.addWidget(self.long_jump_message)
        layout.addStretch()
        return page

    def _open_long_jump(self) -> None:
        if (
            self.state.get("phase") in ACTIVE_PHASES
            or self._recording_test_busy()
            or any(panel.busy for panel in self.sync_panels)
        ):
            self.long_jump_message.setText("请在当前测试保存完成后打开跳远录像复核。")
            self.long_jump_message.show()
            return
        from sport_vision.desktop.long_jump import LongJumpReviewDialog

        self.long_jump_message.hide()
        dialog = LongJumpReviewDialog(self, output=self.data_dir / "long-jump-reviews")
        dialog.exec()
        dialog.deleteLater()

    def _review_selected(self) -> None:
        record = self._selected_record()
        if record:
            self._load_review(record["attempt_id"], False)

    def _review_current(self) -> None:
        if self._attempt_id:
            self._load_review(self._attempt_id, True)

    def _load_review(self, attempt_id: str, current: bool) -> None:
        self.jobs.submit(
            lambda: self._records_call("get", attempt_id),
            lambda value, error: self._open_review(value, error, current),
        )

    def _open_review(self, record, error, current: bool) -> None:
        if error or not record:
            self.feedback.setText("无法读取本轮记录，请稍后重试。")
            return
        dialog = ReviewDialog(record, self)
        if dialog.exec() != QDialog.Accepted:
            dialog.deleteLater()
            return
        values = dialog.values()
        dialog.deleteLater()
        self.confirm_button.setEnabled(False)

        def saved(_value, error):
            if error:
                self.feedback.setText("复核结果保存失败，请重试。")
                self.record_message.setText("复核结果保存失败，请重试。")
            elif current and self._attempt_id == record["attempt_id"]:
                self._disposition = True
                self.feedback.setText(
                    "结果已确认。" if values["decision"] == "confirmed" else "已标记为需要重测。"
                )
            self._apply_state({})
            self._query_records()
            if not error and record.get("class_id"):
                for panel in self.sync_panels:
                    if panel.controller:
                        panel._command("refresh_roster")
            if not error and record.get("class_id") == self.single_roster.class_id:
                self.single_roster.refresh(assign=not self.state.get("attempt"))

        self.jobs.submit(
            lambda: self._records_call("review", record["attempt_id"], **values), saved
        )

    def _retake(self) -> None:
        record = self._selected_record()
        if record is None:
            return
        if not record.get("finished_at"):
            self.record_message.setText("这条测试记录尚未结束，不能重测。")
            return
        if self.state.get("phase") in ACTIVE_PHASES or self._attempt_id:
            self.record_message.setText("请先结束当前轮次并进入下一位。")
            return
        if record.get("class_id"):
            if any(panel.busy for panel in self.sync_panels):
                self.record_message.setText("请先处理同步测试的本组结果并进入下一组。")
                return
            self.retake_record.setEnabled(False)

            def saved(_value, error):
                self.retake_record.setEnabled(True)
                if error:
                    self.record_message.setText("重测安排保存失败，请重试。")
                    return
                latest = _value or record
                if latest.get("group_id"):
                    panel = self._active_sync_panel() or self.quad
                    panel._ensure_controller()
                    panel._command("select_class", class_id=record["class_id"])
                    panel._command("list_classes")
                    self.navigation.setCurrentRow(self.pages.indexOf(panel))
                else:
                    if any(panel.has_connections for panel in self.sync_panels):
                        self.record_message.setText(
                            "已安排重测，请断开同步测试摄像头后在现场测试选择班级。"
                        )
                        return
                    self.exercise.setCurrentIndex(self.exercise.findData(record["exercise"]))
                    self.navigation.setCurrentRow(0)
                    self.single_roster.refresh(assign=True, class_id=record["class_id"])

            def request_retake():
                from sport_vision.storage.class_roster import ClassRoster

                return ClassRoster(self.data_dir / "records.sqlite3").request_retake(
                    record["attempt_id"]
                )

            self.jobs.submit(
                request_retake,
                saved,
            )
            return
        self.single_roster.use_manual()
        self.student_id.setText(record.get("student_id", ""))
        self.student_name.setText(record.get("student_name", ""))
        self.exercise.setCurrentIndex(max(0, self.exercise.findData(record.get("exercise"))))
        self.retry_of = record["attempt_id"]
        self.navigation.setCurrentRow(0)
        self.feedback.setText("已载入重测学生，请点击准备本轮。")

    def _export(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "导出测试记录", "测试记录.csv", "CSV 文件 (*.csv)"
        )
        if not path:
            return
        filters = self._filters()
        self.export_button.setEnabled(False)

        def exported(_value, error):
            self.export_button.setEnabled(True)
            self.record_message.setText("导出失败，请检查文件是否被占用。" if error else "已导出。")

        self.jobs.submit(lambda: self._records_call("export_csv", path, filters=filters), exported)

    def closeEvent(self, event) -> None:
        if (
            self._controller_closed
            and self._quad_closed
            and self._dual_closed
            and self._recording_test_closed
            and not self.jobs.busy
        ):
            self.jobs.shutdown()
            self.frame_timer.stop()
            self.close_timer.stop()
            event.accept()
            return
        event.ignore()
        if not self._closing:
            self._closing = True
            self._close_ack = self._close_error = False
            self.centralWidget().setEnabled(False)
            self.feedback.setText("正在保存并关闭……")
            self.recording_test.shutdown()
            for panel in self.sync_panels:
                panel.shutdown()
            self.close_timer.start()

    def _sync_started(self, panel) -> None:
        if panel is self.quad:
            self._quad_closed = False
        elif panel is self.dual:
            self._dual_closed = False

    def _quad_finished_close(self) -> None:
        self._quad_closed = True
        self._close_controller_when_ready()

    def _dual_finished_close(self) -> None:
        self._dual_closed = True
        self._close_controller_when_ready()

    def _recording_test_finished_close(self) -> None:
        self._recording_test_closed = True
        self._close_controller_when_ready()

    def _close_controller_when_ready(self) -> None:
        if (
            self._closing
            and self._quad_closed
            and self._dual_closed
            and self._recording_test_closed
            and not self._controller_closed
            and not self._controller_close_requested
        ):
            self._controller_close_requested = True
            self.controller.close()

    def _quad_close_rejected(self, message: str) -> None:
        self._sync_close_rejected(self.quad, message)

    def _dual_close_rejected(self, message: str) -> None:
        self._sync_close_rejected(self.dual, message)

    def _sync_close_rejected(self, panel, message: str) -> None:
        self._closing = False
        self.close_timer.stop()
        self.centralWidget().setEnabled(True)
        panel.feedback.setText(message)
        self.navigation.setCurrentRow(self.pages.indexOf(panel))

    def _finish_close(self) -> None:
        if (
            self._closing
            and self._controller_closed
            and self._quad_closed
            and self._dual_closed
            and self._recording_test_closed
            and not self.jobs.busy
        ):
            self.close()
