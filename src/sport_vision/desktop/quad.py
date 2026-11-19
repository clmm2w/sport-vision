"""多人仰卧起坐页面；只发送操作和展示后台状态。"""

import hashlib
from pathlib import Path
from threading import Lock

from PySide6.QtCore import QObject, QTimer, Qt, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from sport_vision.camera.camera_source import hikvision_url
from sport_vision.common import ui_text
from sport_vision.desktop.widgets import VideoPreview


def default_devices() -> list[dict]:
    return [
        dict(
            host=f"192.168.11.{81 + i}",
            username="admin",
            port=554,
            channel=1,
            substream=False,
            name=f"{i + 1}号机位",
        )
        for i in range(4)
    ]


class QuadDeviceDialog(QDialog):
    def __init__(self, devices: list[dict], passwords: list[str], parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("四路海康摄像头")
        self.resize(900, 440)
        self.fields = []
        layout = QVBoxLayout(self)
        grid = QGridLayout()
        for lane, device in enumerate(devices):
            form = QFormLayout()
            host, user, password = (
                QLineEdit(device["host"]),
                QLineEdit(device.get("username", "admin")),
                QLineEdit(passwords[lane]),
            )
            password.setEchoMode(QLineEdit.Password)
            show, remember = QCheckBox("显示密码"), QCheckBox("记住密码")
            show.toggled.connect(
                lambda checked, field=password: field.setEchoMode(
                    QLineEdit.Normal if checked else QLineEdit.Password
                )
            )
            port, channel = QSpinBox(), QSpinBox()
            port.setRange(1, 65535)
            port.setValue(device.get("port", 554))
            channel.setRange(1, 999)
            channel.setValue(device.get("channel", 1))
            stream = QComboBox()
            stream.addItems(["主码流", "子码流"])
            stream.setCurrentIndex(int(device.get("substream", False)))
            form.addRow(QLabel(f"{lane + 1} 号机位"))
            enabled = QCheckBox("启用机位")
            enabled.setChecked(device.get("enabled", True))
            form.addRow(enabled)
            form.addRow("IP", host)
            form.addRow("账号", user)
            form.addRow("密码", password)
            checks = QHBoxLayout()
            checks.addWidget(show)
            checks.addWidget(remember)
            form.addRow(checks)
            advanced = QCheckBox("高级选项")
            panel = QWidget()
            extra = QFormLayout(panel)
            extra.setContentsMargins(0, 0, 0, 0)
            extra.addRow("端口", port)
            extra.addRow("通道", channel)
            extra.addRow("码流", stream)
            panel.hide()
            advanced.toggled.connect(panel.setVisible)
            form.addRow(advanced)
            form.addRow(panel)
            grid.addLayout(form, 0, lane)
            self.fields.append(
                dict(
                    host=host,
                    username=user,
                    password=password,
                    remember=remember,
                    port=port,
                    channel=channel,
                    substream=stream,
                    enabled=enabled,
                )
            )
        layout.addLayout(grid)
        self.message = QLabel()
        self.message.setWordWrap(True)
        layout.addWidget(self.message)
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Save).setText("保存配置")
        buttons.button(QDialogButtonBox.Cancel).setText("取消")
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def values(self) -> tuple[list[dict], list[str], list[bool]]:
        devices, passwords, remember = [], [], []
        for lane, fields in enumerate(self.fields):
            devices.append(
                dict(
                    host=fields["host"].text().strip(),
                    username=fields["username"].text().strip(),
                    port=fields["port"].value(),
                    channel=fields["channel"].value(),
                    substream=bool(fields["substream"].currentIndex()),
                    name=f"{lane + 1}号机位",
                    enabled=fields["enabled"].isChecked(),
                )
            )
            passwords.append(fields["password"].text())
            remember.append(fields["remember"].isChecked())
        return devices, passwords, remember

    def _accept(self) -> None:
        devices, passwords, _ = self.values()
        try:
            sources = [
                hikvision_url(
                    row["host"],
                    row["port"],
                    row["username"],
                    password,
                    row["channel"],
                    substream=row["substream"],
                )
                for row, password in zip(devices, passwords)
                if row["enabled"]
            ]
            identities = {
                (row["host"], row["port"], row["channel"]) for row in devices if row["enabled"]
            }
            if not sources or len(identities) != len(sources):
                raise ValueError("请启用至少一个机位，启用机位使用不同的摄像头或通道。")
        except ValueError as error:
            self.message.setText(str(error))
            return
        self.accept()


class _Bridge(QObject):
    event = Signal(str, object)


class QuadPanel(QWidget):
    closed = Signal()
    close_rejected = Signal(str)

    def __init__(self, host, controller_factory=None, *, lanes=(0, 1, 2, 3)) -> None:
        super().__init__(host)
        self.host, self.data_dir = host, Path(host.data_dir)
        self.lanes = tuple(sorted(lanes))
        self.is_dual = len(self.lanes) == 2
        self.mode_name = "两人同步" if self.is_dual else "四人同步"
        self._class_settings_key = "dual_class_id" if self.is_dual else "quad_class_id"
        self._factory = controller_factory
        self.controller = None
        self.state: dict = {}
        self._passwords = [""] * 4
        self._lock = Lock()
        self._frames: dict = {}
        self._disposition = False
        self._reviewed: set[str] = set()
        self._closed = False
        self._connecting = False
        self._preparing = False
        self._lane_change_pending = False
        self._importing = False
        self._classes_loaded = False
        self._roster_dialog = None
        self._credential_version = 0
        self.bridge = _Bridge(self)
        self.bridge.event.connect(self._event)
        self._build()
        self.timer = QTimer(self)
        self.timer.setInterval(33)
        self.timer.timeout.connect(self._show_frames)
        self.timer.start()
        self._apply({})

    def _build(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 14, 18, 14)
        layout.setSpacing(4)
        header = QHBoxLayout()
        title = QLabel(f"{self.mode_name} · 仰卧起坐")
        title.setFont(QFont("Microsoft YaHei UI", 19, QFont.Bold))
        header.addWidget(title)
        header.addStretch()
        self.clock = QLabel("01:00")
        self.clock.setFont(QFont("Microsoft YaHei UI", 30, QFont.Bold))
        header.addWidget(self.clock)
        self.configure = QPushButton("配置摄像头" if self.is_dual else "配置四路摄像头")
        self.configure.clicked.connect(self._configure)
        self.connect_button = QPushButton(
            f"连接 {self.lanes[0] + 1}、{self.lanes[1] + 1} 号机位"
            if self.is_dual
            else "连接已启用机位"
        )
        self.connect_button.clicked.connect(self._connect)
        self.disconnect_button = QPushButton("断开摄像头")
        self.disconnect_button.clicked.connect(lambda: self._command("disconnect"))
        layout.addLayout(header)
        devices = QHBoxLayout()
        self.lane_pickers = []
        if self.is_dual:
            for index, lane in enumerate(self.lanes):
                picker = QComboBox()
                for choice in range(4):
                    picker.addItem(f"{choice + 1} 号机位", choice)
                picker.setCurrentIndex(lane)
                picker.currentIndexChanged.connect(self._select_lanes)
                devices.addWidget(picker)
                self.lane_pickers.append(picker)
        self.addresses = QLabel()
        self._show_addresses(default_devices())
        devices.addWidget(self.addresses, 1)
        for widget in (self.configure, self.connect_button, self.disconnect_button):
            devices.addWidget(widget)
        layout.addLayout(devices)
        classes = QHBoxLayout()
        self.class_picker = QComboBox()
        self.class_picker.setMinimumWidth(170)
        self.class_picker.addItem("手动填写", "")
        self.class_picker.currentIndexChanged.connect(self._select_class)
        self.import_roster = QPushButton("导入班级名单")
        self.import_roster.clicked.connect(self._import_roster)
        self.show_roster = QPushButton("查看名单")
        self.show_roster.clicked.connect(self._show_roster)
        self.class_progress = QLabel()
        self.class_progress.setWordWrap(True)
        classes.addWidget(self.class_picker)
        classes.addWidget(self.import_roster)
        classes.addWidget(self.show_roster)
        classes.addWidget(self.class_progress, 1)
        layout.addLayout(classes)
        grid = self.card_grid = QGridLayout()
        self.cards = []
        for lane in range(4):
            card = QFrame(self)
            card.setObjectName("quadCard")
            card.setStyleSheet("QFrame#quadCard {border: 1px solid #d6e0ea; border-radius: 8px;}")
            body = QVBoxLayout(card)
            body.setContentsMargins(8, 8, 8, 8)
            body.setSpacing(4)
            top = QHBoxLayout()
            number = QLabel(f"{lane + 1} 号机位")
            number.setFont(QFont("Microsoft YaHei UI", 12, QFont.Bold))
            sid, name = QLineEdit(), QLineEdit()
            sid.setPlaceholderText("学生编号（可留空）")
            name.setPlaceholderText("姓名（可留空）")
            top.addWidget(number)
            top.addWidget(sid, 1)
            top.addWidget(name, 1)
            body.addLayout(top)
            middle = QHBoxLayout()
            preview = VideoPreview()
            preview.setMinimumSize(220, 90)
            middle.addWidget(preview, 1)
            side = QVBoxLayout()
            count = QLabel("—")
            count.setAlignment(Qt.AlignCenter)
            count.setFont(QFont("Microsoft YaHei UI", 40, QFont.Bold))
            count.setMinimumWidth(94)
            count.setStyleSheet("color: #116e96; border: 0;")
            side.addWidget(count, 1)
            review = QPushButton("确认结果")
            review.clicked.connect(lambda _checked=False, lane=lane: self._review(lane))
            side.addWidget(review)
            middle.addLayout(side)
            body.addLayout(middle, 1)
            message = QLabel("尚未连接")
            message.setWordWrap(True)
            message.setMinimumHeight(38)
            body.addWidget(message)
            if lane in self.lanes:
                position = self.lanes.index(lane)
                grid.addWidget(card, position // 2, position % 2)
            else:
                card.hide()
            self.cards.append(
                dict(
                    widget=card,
                    student_id=sid,
                    student_name=name,
                    preview=preview,
                    count=count,
                    message=message,
                    review=review,
                )
            )
        layout.addLayout(grid, 1)
        self.feedback = QLabel()
        self.feedback.setWordWrap(True)
        layout.addWidget(self.feedback)
        controls = QHBoxLayout()
        self.prepare = QPushButton("全体准备")
        self.prepare.setProperty("primary", True)
        self.stop = QPushButton("结束本轮")
        self.reset = QPushButton("复位")
        self.defer = QPushButton("稍后复核")
        self.next = QPushButton("下一组")
        self.retry = QPushButton("重试保存")
        self.prepare.clicked.connect(self._prepare)
        self.stop.clicked.connect(lambda: self._command("stop"))
        self.reset.clicked.connect(lambda: self._command("reset"))
        self.defer.clicked.connect(self._defer)
        self.next.clicked.connect(self._next)
        self.retry.clicked.connect(lambda: self._command("retry_save"))
        for button in (self.prepare, self.stop, self.reset, self.defer, self.next, self.retry):
            controls.addWidget(button)
        layout.addLayout(controls)

    @property
    def busy(self) -> bool:
        return bool(
            self.state.get("has_group")
            or self.state.get("changing_group")
            or self._connecting
            or self._preparing
            or self._importing
        )

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self._closed and not getattr(self.host, "_closing", False):
            self._ensure_controller()
        if not self._classes_loaded and not self._closed:
            self._ensure_controller()
            self._command("list_classes")
        elif self.controller and not self._closed:
            self._command("refresh_roster")

    def _ensure_controller(self) -> None:
        if getattr(self.host, "_closing", False):
            return
        if self.controller is None or self._closed:
            if self._factory is None:
                from sport_vision.application.quad_controller import QuadController

                self._factory = QuadController
            if self._closed:
                self.state = {}
                self._connecting = self._preparing = self._importing = False
                self._lane_change_pending = False
                self._classes_loaded = self._disposition = False
                self._reviewed.clear()
                with self._lock:
                    self._frames.clear()
                self._apply({})
            self._closed = False
            started = getattr(self.host, "_sync_started", None)
            if started:
                started(self)
            options = {"enabled_lanes": self.lanes} if self.is_dual else {}
            self.controller = self._factory(self._receive, data_dir=self.data_dir, **options)
            self.timer.start()

    def _classes_received(self, classes: list[dict]) -> None:
        selected = (self.state.get("class_roster") or {}).get("class_id")
        saved = self.host.settings.get(self._class_settings_key, "")
        target = selected if selected is not None else saved
        self.class_picker.blockSignals(True)
        self.class_picker.clear()
        self.class_picker.addItem("手动填写", "")
        for roster in classes:
            self.class_picker.addItem(roster["class_name"], roster["class_id"])
        index = self.class_picker.findData(target)
        self.class_picker.setCurrentIndex(max(0, index))
        self.class_picker.blockSignals(False)
        if target and index >= 0 and selected is None:
            self._command("select_class", class_id=target)
        self._classes_loaded = True

    def _select_class(self) -> None:
        if (
            self.state.get("has_group")
            or self.state.get("changing_group")
            or self.state.get("closing")
            or self._importing
        ):
            return
        self._ensure_controller()
        self._command("select_class", class_id=self.class_picker.currentData() or "")

    def _import_roster(self) -> None:
        if (
            self.state.get("has_group")
            or self.state.get("changing_group")
            or self.state.get("closing")
            or self._importing
        ):
            return
        if not self.host.state.get("initialized") or self.host._controller_closed:
            self.feedback.setText("客户端尚未就绪，请等待初始化完成后导入。")
            return
        path, _ = QFileDialog.getOpenFileName(self, "选择班级名单", "", "班级名单 (*.csv)")
        if not path:
            return
        from sport_vision.desktop.roster import RosterImportDialog

        dialog = RosterImportDialog(path, self)
        if dialog.exec() == QDialog.Accepted:
            self._ensure_controller()
            self._importing = True
            self._apply(self.state)
            self.feedback.setText("正在导入班级名单")
            self._command("import_roster", path=path, class_name=dialog.class_name.text().strip())
        dialog.deleteLater()

    def _show_roster(self) -> None:
        roster = self.state.get("class_roster")
        if not roster:
            return
        from sport_vision.desktop.roster import RosterDialog

        dialog = RosterDialog(roster, self)
        self._roster_dialog = dialog
        self._command("refresh_roster")
        dialog.exec()
        self._roster_dialog = None
        dialog.deleteLater()

    @property
    def has_connections(self) -> bool:
        return bool(self.state.get("connecting")) or any(
            row.get("source_open") or row.get("connected") or row.get("phase") == "connecting"
            for row in self.state.get("lanes", [])
        )

    def load_settings(self) -> None:
        devices = self.host.settings.get("quad_devices") or default_devices()
        if len(devices) != 4:
            devices = default_devices()
        self.devices = devices
        if self.is_dual:
            lanes = self.host.settings.get("dual_lanes", self.lanes)
            if self._valid_dual_lanes(lanes) and not self.busy and not self.has_connections:
                self._set_lanes(tuple(lanes))
                self._command("configure_lanes", enabled_lanes=self.lanes)
        self._show_addresses(devices)
        self._credential_version += 1
        version = self._credential_version

        def load():
            from sport_vision.camera.camera_credentials import load_prefill_password

            return [
                load_prefill_password(
                    row["host"], row.get("port", 554), row.get("username", "admin")
                )
                or ""
                for row in devices
            ]

        def loaded(values, error):
            if version != self._credential_version:
                return
            if error:
                self.feedback.setText("无法读取已保存的密码，请在摄像头配置中填写。")
            else:
                self._passwords = values

        self.host.jobs.submit(load, loaded)
        if self.controller:
            self._command("list_classes")

    def _show_addresses(self, devices: list[dict]) -> None:
        self.addresses.setText(" / ".join(devices[lane]["host"] for lane in self.lanes))

    @staticmethod
    def _valid_dual_lanes(lanes) -> bool:
        return (
            isinstance(lanes, (list, tuple))
            and len(lanes) == 2
            and all(type(lane) is int and 0 <= lane < 4 for lane in lanes)
            and lanes[0] != lanes[1]
        )

    def _set_lanes(self, lanes: tuple[int, int]) -> None:
        lanes = tuple(sorted(lanes))
        self.lanes = lanes
        for picker, lane in zip(self.lane_pickers, lanes):
            picker.blockSignals(True)
            picker.setCurrentIndex(lane)
            picker.blockSignals(False)
        for lane, card in enumerate(self.cards):
            self.card_grid.removeWidget(card["widget"])
            if lane in lanes:
                self.card_grid.addWidget(card["widget"], 0, lanes.index(lane))
                card["widget"].show()
            else:
                card["widget"].hide()
        self.connect_button.setText(f"连接 {lanes[0] + 1}、{lanes[1] + 1} 号机位")
        self._show_addresses(getattr(self, "devices", default_devices()))

    def _select_lanes(self) -> None:
        lanes = tuple(picker.currentData() for picker in self.lane_pickers)
        if self.busy or self.has_connections or self.state.get("closing"):
            self._set_lanes(self.lanes)
            return
        if not self._valid_dual_lanes(lanes):
            self._set_lanes(self.lanes)
            self.feedback.setText("请选择两个不同的机位。")
            return
        lanes = tuple(sorted(lanes))
        self._set_lanes(lanes)
        self.host.settings["dual_lanes"] = list(lanes)
        self.host._save_settings()
        self._lane_change_pending = self.controller is not None
        self._command("configure_lanes", enabled_lanes=lanes)

    def _configure(self) -> None:
        dialog = QuadDeviceDialog(
            getattr(self, "devices", default_devices()), self._passwords, self
        )
        if dialog.exec() == QDialog.Accepted:
            self.devices, self._passwords, remember = dialog.values()
            self._credential_version += 1
            self.host.settings["quad_devices"] = self.devices
            self.host._save_settings()
            self._show_addresses(self.devices)
            for panel in getattr(self.host, "sync_panels", ()):
                if panel is not self:
                    panel.devices = [dict(row) for row in self.devices]
                    panel._passwords = list(self._passwords)
                    panel._credential_version += 1
                    panel._show_addresses(panel.devices)
            devices, passwords = [dict(row) for row in self.devices], list(self._passwords)

            def save():
                from sport_vision.camera.camera_credentials import save_camera_password

                for row, password, selected in zip(devices, passwords, remember):
                    if selected:
                        save_camera_password(row["host"], password, row["port"], row["username"])

            self.host.jobs.submit(
                save,
                lambda _value, error: (
                    self.feedback.setText("密码保存失败，请检查 Windows 凭据管理器。")
                    if error
                    else None
                ),
            )
        dialog.deleteLater()

    def _connect(self) -> None:
        if getattr(getattr(self.host, "recording_test", None), "busy", False):
            self.feedback.setText("请先停止录像测试并等待保存完成。")
            return
        if (
            self.host._attempt_id
            or getattr(self.host, "_connecting", False)
            or self.host.state.get("source_open")
            or self.host.state.get("connected")
            or self.host.state.get("phase") == "connecting"
        ):
            self.feedback.setText("请先在设备与设置中断开单人机位。")
            return
        for panel in getattr(self.host, "sync_panels", ()):
            if panel is not self and (panel.busy or panel.has_connections):
                self.feedback.setText(f"请先结束{panel.mode_name}测试并断开摄像头。")
                return
        if not self.host.state.get("initialized") or self.host._controller_closed:
            self.feedback.setText("请等待客户端初始化完成。")
            return
        try:
            lanes = []
            for lane, (row, password) in enumerate(
                zip(getattr(self, "devices", default_devices()), self._passwords)
            ):
                if lane not in self.lanes or (not self.is_dual and not row.get("enabled", True)):
                    continue
                source = hikvision_url(
                    row["host"],
                    row["port"],
                    row["username"],
                    password,
                    row["channel"],
                    substream=row["substream"],
                )
                key = hashlib.sha256(
                    f"{row['host']}:{row['port']}:{row['channel']}".encode()
                ).hexdigest()[:24]
                lanes.append(
                    dict(
                        source=source,
                        device_name=row["name"],
                        device_key=key,
                        station_id=str(lane + 1),
                    )
                )
            if not lanes:
                raise ValueError("请在摄像头配置中启用至少一个机位。")
            self._ensure_controller()
            self.timer.start()
            self._connecting = True
            for picker in self.lane_pickers:
                picker.setEnabled(False)
            self._command(
                "connect", lanes=lanes, speech_enabled=self.host.speech_enabled.isChecked()
            )
        except ValueError as error:
            self.feedback.setText(str(error))

    def _command(self, name: str, **kwargs) -> None:
        if self.controller:
            self.controller.command(name, **kwargs)

    def _prepare(self) -> None:
        self._preparing = True
        for picker in self.lane_pickers:
            picker.setEnabled(False)
        self._disposition = False
        self._reviewed.clear()
        students = [
            {key: card[key].text() for key in ("student_id", "student_name")} for card in self.cards
        ]
        self._command(
            "prepare",
            students=students,
            speech_enabled=self.host.speech_enabled.isChecked(),
            recording_enabled=self.host.recording_enabled.isChecked(),
            recording_dir=self.host.recording_dir.text().strip() or None,
        )

    def _defer(self) -> None:
        self._disposition = True
        self._apply(self.state)

    def _next(self) -> None:
        self._command("next")

    def _receive(self, kind: str, value) -> None:
        if kind == "frame":
            with self._lock:
                self._frames[value[0]] = value[1]
        else:
            self.bridge.event.emit(kind, value)

    def _show_frames(self) -> None:
        with self._lock:
            frames, self._frames = self._frames, {}
        for lane, frame in frames.items():
            self.cards[lane]["preview"].set_frame(frame)

    def _event(self, kind: str, value) -> None:
        if kind == "state":
            if (
                self.state.get("has_group")
                and not value.get("has_group")
                and not self.state.get("resetting")
            ):
                for card in self.cards:
                    card["student_id"].clear()
                    card["student_name"].clear()
                self._disposition = False
            self._apply(value)
        elif kind == "classes":
            self._classes_received(value)
        elif kind == "roster_done":
            self._importing = False
            message = self.feedback.text()
            self._apply(self.state)
            self.feedback.setText(message)
        elif kind == "error":
            self.feedback.setText(str(value))
            self._connecting = False
            self._preparing = False
            if self._lane_change_pending:
                self._lane_change_pending = False
                configured = self.state.get("configured_lanes")
                if self._valid_dual_lanes(configured):
                    self._set_lanes(tuple(configured))
                    self.host.settings["dual_lanes"] = list(self.lanes)
                    self.host._save_settings()
        elif kind == "closed":
            self._closed = True
            self.timer.stop()
            self.closed.emit()
        elif kind == "close_rejected":
            self.close_rejected.emit(str(value))
        elif kind == "reset_completed":
            self._disposition = False
            self._reviewed.clear()

    def _apply(self, state: dict) -> None:
        previous_class = (self.state.get("class_roster") or {}).get("class_id", "")
        self.state = state
        if state.get("has_group"):
            self._preparing = False
        configured = state.get("configured_lanes")
        if self.is_dual and self._valid_dual_lanes(configured):
            if tuple(configured) == self.lanes:
                self._lane_change_pending = False
            elif not self._lane_change_pending:
                self._set_lanes(tuple(configured))
        roster = state.get("class_roster")
        selected = (roster or {}).get("class_id", "")
        if selected != previous_class:
            self.host.settings[self._class_settings_key] = selected
            self.host._save_settings()
            if not roster:
                for card in self.cards:
                    card["student_id"].clear()
                    card["student_name"].clear()
        index = self.class_picker.findData(selected)
        if index >= 0:
            self.class_picker.blockSignals(True)
            self.class_picker.setCurrentIndex(index)
            self.class_picker.blockSignals(False)
        lanes = state.get("lanes", [])
        enabled_lanes = [
            row for lane, row in enumerate(lanes) if lane in self.lanes and row.get("enabled", True)
        ]
        if enabled_lanes and all(
            row.get("connected") or row.get("phase") == "error" for row in enabled_lanes
        ):
            self._connecting = False
        locked = bool(state.get("has_group") or state.get("changing_group") or state.get("closing"))
        self.class_picker.setEnabled(not locked and not self._importing)
        self.import_roster.setEnabled(not locked and not self._importing)
        self.show_roster.setEnabled(bool(roster) and not self._importing)
        if roster:
            if self._roster_dialog:
                self._roster_dialog.update_roster(roster)
            completed = roster.get("completed", 0)
            progress = [
                f"已完成 {completed}/{roster.get('total', 0)} 人",
                f"待测 {roster.get('waiting', roster.get('pending', 0))} 人",
            ]
            for count, text in (
                (roster.get("testing", 0), "测试中"),
                (completed - roster.get("confirmed", completed), "待复核"),
                (roster.get("retake", 0), "需重测"),
            ):
                if count:
                    progress.append(f"{text} {count} 人")
            self.class_progress.setText(" · ".join(progress))
        else:
            self.class_progress.clear()
        phase = state.get("phase", "idle")
        remaining = int(state.get("remaining", 60))
        self.clock.setText(
            "准备中"
            if phase in {"prep", "waiting"}
            else str(remaining)
            if phase == "scheduled"
            else f"{remaining // 60:02d}:{remaining % 60:02d}"
        )
        default_feedback = (
            f"请连接 {self.lanes[0] + 1}、{self.lanes[1] + 1} 号机位"
            if self.is_dual
            else "请配置并连接四路摄像头"
        )
        self.feedback.setText(state.get("feedback", default_feedback))
        self.configure.setEnabled(not locked and not self._connecting)
        self.connect_button.setEnabled(not locked and not self._connecting)
        self.disconnect_button.setEnabled(not locked and bool(self.controller))
        for picker in self.lane_pickers:
            picker.setEnabled(
                not locked
                and not self._connecting
                and not self._preparing
                and not self.has_connections
            )
        self.prepare.setEnabled(
            bool(state.get("can_prepare"))
            and not self._importing
            and (not roster or bool(state.get("assigned_students")))
        )
        self.stop.setEnabled(
            bool(state.get("has_group"))
            and phase in {"prep", "waiting", "scheduled", "running"}
            and not state.get("resetting")
            and not state.get("changing_group")
            and not state.get("closing")
        )
        self.reset.setEnabled(
            bool(self.controller)
            and not state.get("resetting")
            and not state.get("changing_group")
            and not state.get("closing")
        )
        self.defer.setEnabled(phase == "finished")
        records = state.get("records", [])
        reviewed = bool(records) and all(row["attempt_id"] in self._reviewed for row in records)
        self.next.setEnabled(bool(state.get("can_next")) and (self._disposition or reviewed))
        self.retry.setVisible(any(row.get("record_status") == "failed" for row in lanes))
        assigned = {str(row["station_id"]): row for row in state.get("assigned_students") or []}
        for lane, card in enumerate(self.cards):
            row = lanes[lane] if lane < len(lanes) else {}
            student = assigned.get(str(lane + 1))
            if roster:
                for key in ("student_id", "student_name"):
                    card[key].setText(student[key] if student else "")
            for key in ("student_id", "student_name"):
                card[key].setEnabled(
                    not locked and not roster and not self._importing and row.get("enabled", True)
                )
                card[key].setPlaceholderText(
                    ""
                    if roster
                    else "学生编号（可留空）"
                    if key == "student_id"
                    else "姓名（可留空）"
                )
            count = row.get("count")
            active = row.get("active", not roster or bool(student))
            if not active:
                count = None
            card["count"].setText("—" if count is None else str(count))
            record = row.get("attempt")
            card["review"].setEnabled(
                bool(
                    active
                    and record
                    and record.get("finished_at")
                    and row.get("record_status") == "saved"
                )
            )
            ready = "已识别运动员" if row.get("person_ready") else "请做好准备，听开始口令"
            feedback = (
                ready
                if phase in {"prep", "waiting", "scheduled"}
                else row.get("feedback", "尚未连接")
            )
            warning = row.get("form_warning") if phase == "running" else None
            if warning:
                feedback = f"{lane + 1}号{warning['message']}"
            card["message"].setStyleSheet("color: #b42318;" if warning else "")
            status = ui_text.status_name(str(row.get("record_status", "not_started")))
            recording = ui_text.status_name(str(row.get("recording_status", "not_started")))
            backend = row.get("inference_backend") or {}
            processor = "显卡" if backend.get("provider") == "DmlExecutionProvider" else "CPU"
            card["message"].setText(
                f"{feedback}\n接收 {row.get('receive_fps', 0):.1f} 帧/秒 · 识别 {row.get('detection_fps', 0):.1f} 帧/秒（{processor}）\n记录：{status} · 录像：{recording}"
            )
            if not active:
                complete = bool(roster) and roster.get("completed", 0) == roster.get("total", 0)
                card["message"].setText("全班测试已完成" if complete else "本组空位")
                if row.get("enabled") is False:
                    card["message"].setText("未启用")
            card["message"].setToolTip(
                backend.get("device", "CPU")
                + "\n解码："
                + ui_text.status_name(row.get("decode_backend", "software_decode"))
                + ("\n" + backend["fallback_reason"] if backend.get("fallback_reason") else "")
            )

    def _review(self, lane: int) -> None:
        record = self.state["lanes"][lane].get("attempt")
        if not record:
            return

        def loaded(value, error):
            if error:
                self.feedback.setText("无法读取本轮记录，请重试。")
                return
            from sport_vision.desktop.window import ReviewDialog

            dialog = ReviewDialog(value, self)
            if dialog.exec() == QDialog.Accepted:
                values = dialog.values()

                def saved(_value, error):
                    if error:
                        self.feedback.setText("复核保存失败，请重试。")
                    else:
                        self._reviewed.add(record["attempt_id"])
                        self._apply(self.state)
                        self._command("refresh_roster")

                self.host.jobs.submit(
                    lambda: self.host._records_call("review", record["attempt_id"], **values), saved
                )
            dialog.deleteLater()

        self.host.jobs.submit(lambda: self.host._records_call("get", record["attempt_id"]), loaded)

    def shutdown(self) -> None:
        if self.controller and not self._closed:
            self.controller.close()
        else:
            self._closed = True
            self.timer.stop()
            self.closed.emit()
