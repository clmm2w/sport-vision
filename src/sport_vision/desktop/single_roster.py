"""单人现场测试的班级名单与连续下一位；读写均交给后台任务。"""

from pathlib import Path

from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QWidget,
)

from sport_vision.application.diagnostics import redact
from sport_vision.desktop.roster import RosterDialog, RosterImportDialog
from sport_vision.storage.class_roster import ClassRoster, parse_roster


class SingleRosterPanel(QWidget):
    def __init__(self, host) -> None:
        super().__init__(host)
        self.host = host
        self.class_id = ""
        self.snapshot = self.student = None
        self.busy = False
        self.advancing = False
        self._version = 0
        self._signature = None
        self._dialog = None
        self._repository = None
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.picker = QComboBox()
        self.picker.setMinimumWidth(170)
        self.picker.addItem("手动填写", "")
        self.picker.currentIndexChanged.connect(self._select)
        self.import_button = QPushButton("导入班级名单")
        self.import_button.clicked.connect(self.import_roster)
        self.view_button = QPushButton("查看名单")
        self.view_button.clicked.connect(self.show_roster)
        self.progress = QLabel()
        self.progress.setWordWrap(True)
        for widget in (self.picker, self.import_button, self.view_button):
            layout.addWidget(widget)
        layout.addWidget(self.progress, 1)

    def _store(self) -> ClassRoster:
        if self._repository is None:
            self._repository = ClassRoster(Path(self.host.data_dir) / "records.sqlite3")
        return self._repository

    def load_settings(self) -> None:
        self.refresh(assign=True, class_id=self.host.settings.get("single_class_id", ""))

    def _locked(self) -> bool:
        state = self.host.state
        group_locked = any(
            panel.busy or panel.has_connections for panel in getattr(self.host, "sync_panels", ())
        )
        return bool(
            self.busy
            or self.advancing
            or self.host._connecting
            or state.get("attempt")
            or state.get("phase")
            in {"connecting", "prep", "waiting", "running", "saving", "awaiting_bar", "confirming"}
            or self.host._closing
            or group_locked
        )

    def _select(self) -> None:
        if self._locked():
            self.render()
            return
        self.refresh(assign=True, class_id=self.picker.currentData() or "")

    def refresh(self, *, assign: bool = False, class_id: str | None = None) -> None:
        target = self.class_id if class_id is None else class_id
        exercise = self.host.exercise.currentData()
        self._version += 1
        version = self._version
        self.busy = True
        self.render()

        def load():
            if not target and not (Path(self.host.data_dir) / "records.sqlite3").exists():
                return [], None, None
            store = self._store()
            classes = store.list_classes()
            roster = store.get_class(target, exercise) if target else None
            students = store.next_students(target, exercise) if target and assign else []
            return classes, roster, students[0] if students else None

        def loaded(value, error):
            if version != self._version:
                return
            self.busy = False
            if exercise != self.host.exercise.currentData():
                self.refresh(assign=assign, class_id=target)
                return
            if error:
                self.host._apply_state({})
                self.host.feedback.setText("读取班级名单失败：" + redact(error))
                self.render()
                return
            classes, roster, student = value
            old_class = self.class_id
            self.class_id, self.snapshot = target, roster
            if assign:
                self.student = student
            self.picker.blockSignals(True)
            self.picker.clear()
            self.picker.addItem("手动填写", "")
            for item in classes:
                self.picker.addItem(item["class_name"], item["class_id"])
            self.picker.setCurrentIndex(max(0, self.picker.findData(target)))
            self.picker.blockSignals(False)
            if self.host.settings.get("single_class_id", "") != target:
                self.host.settings["single_class_id"] = target
                self.host._save_settings()
            if assign and not self.host.state.get("attempt"):
                if roster or old_class:
                    self.host.retry_of = None
                if roster:
                    self.host.student_id.setText(student["student_id"] if student else "")
                    self.host.student_name.setText(student["student_name"] if student else "")
                elif old_class:
                    self.host.student_id.clear()
                    self.host.student_name.clear()
            if self._dialog and roster:
                self._dialog.update_roster(roster)
            self.host._apply_state({})
            if assign and roster:
                self.host.feedback.setText(
                    "请核对学生后准备本轮。" if student else "本班当前项目已测完，请复核成绩。"
                )

        self.host.jobs.submit(load, loaded)

    def import_roster(self) -> None:
        if self._locked():
            return
        if not self.host.state.get("initialized") or self.host._controller_closed:
            self.host.feedback.setText("客户端尚未就绪，请等待初始化完成后导入。")
            return
        path, _ = QFileDialog.getOpenFileName(self, "选择班级名单", "", "班级名单 (*.csv)")
        if not path:
            return
        dialog = RosterImportDialog(path, self)
        if dialog.exec() != QDialog.Accepted:
            dialog.deleteLater()
            return
        name = dialog.class_name.text().strip()
        dialog.deleteLater()
        self.busy = True
        self.render()

        def imported(classes, error):
            self.busy = False
            if error:
                self.host._apply_state({})
                self.host.feedback.setText("导入失败：" + redact(error))
                return
            self.refresh(assign=True, class_id=classes[0]["class_id"])
            # 同步测试页面下次显示时重新读取共享班级列表。
            for panel in self.host.sync_panels:
                panel._classes_loaded = False

        self.host.jobs.submit(
            lambda: self._store().import_students(parse_roster(Path(path), name)), imported
        )

    def show_roster(self) -> None:
        if not self.snapshot:
            return
        dialog = RosterDialog(self.snapshot, self)
        self._dialog = dialog
        self.refresh()
        dialog.exec()
        self._dialog = None
        dialog.deleteLater()

    def on_state(self) -> None:
        state = self.host.state
        record = state.get("attempt") or {}
        signature = (
            self.host.exercise.currentData(),
            record.get("attempt_id"),
            bool(record.get("finished_at")),
            state.get("record_status") == "saved",
        )
        changed = signature != self._signature
        self._signature = signature
        if self.class_id and not self.busy and changed:
            if not record and self.advancing:
                self.advancing = False
                self.refresh(assign=True)
            elif not record and self.snapshot.get("exercise") != signature[0]:
                self.refresh(assign=True)
            elif record.get("class_id") == self.class_id:
                self.refresh()
        self.render()

    def begin_next(self) -> None:
        self.advancing = True
        self.render()

    def use_manual(self) -> None:
        """历史单人试测重测时退出班级，保留后续载入的原学生与重测关联。"""
        self._version += 1
        self.busy = self.advancing = False
        self.class_id = ""
        self.snapshot = self.student = None
        self.host.settings["single_class_id"] = ""
        self.host._save_settings()
        self.host._apply_state({})

    def command_done(self, value: dict) -> None:
        if value.get("token") == "single_class_next" and not value.get("accepted"):
            self.advancing = False
            self.host._apply_state({})

    def render(self) -> None:
        locked = self._locked()
        self.picker.setEnabled(not locked)
        self.import_button.setEnabled(not locked)
        self.view_button.setEnabled(bool(self.snapshot) and not self.busy)
        index = self.picker.findData(self.class_id)
        if index >= 0:
            self.picker.blockSignals(True)
            self.picker.setCurrentIndex(index)
            self.picker.blockSignals(False)
        roster = self.snapshot
        if roster:
            completed = roster["completed"]
            self.progress.setText(
                f"已完成 {completed}/{roster['total']} 人 · 待测 {roster['waiting']} 人"
                f" · 待复核 {completed - roster['confirmed']} 人 · 需重测 {roster['retake']} 人"
            )
        else:
            self.progress.clear()
        if hasattr(self.host, "student_id"):
            if self.class_id or self.busy or self.advancing:
                self.host.student_id.setEnabled(False)
                self.host.student_name.setEnabled(False)
            if self.busy or self.advancing:
                self.host.exercise.setEnabled(False)
                self.host.prepare_button.setEnabled(False)
                self.host.next_button.setEnabled(False)
            elif self.class_id and self.student is None:
                self.host.prepare_button.setEnabled(False)
