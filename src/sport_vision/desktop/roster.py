"""班级名单导入与查看窗口。"""

from pathlib import Path

from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from sport_vision.common import ui_text


class RosterImportDialog(QDialog):
    def __init__(self, path: str, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("导入班级名单")
        self.resize(470, 180)
        layout = QVBoxLayout(self)
        filename = QLabel(Path(path).name)
        filename.setWordWrap(True)
        layout.addWidget(filename)
        form = QFormLayout()
        self.class_name = QLineEdit(Path(path).stem)
        form.addRow("班级名称", self.class_name)
        layout.addLayout(form)
        hint = QLabel("CSV 列：学生编号（或学号）、姓名；可选班级。文件有班级列时按该列导入。")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        self.message = QLabel()
        self.message.setWordWrap(True)
        layout.addWidget(self.message)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("导入")
        buttons.button(QDialogButtonBox.Cancel).setText("取消")
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _accept(self) -> None:
        if not self.class_name.text().strip():
            self.message.setText("请填写班级名称。")
            return
        self.accept()


class RosterDialog(QDialog):
    def __init__(self, roster: dict, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(roster["class_name"] + " · 班级名单")
        self.resize(650, 480)
        layout = QVBoxLayout(self)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["顺序", "学生编号", "姓名", "测试状态"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.verticalHeader().setVisible(False)
        layout.addWidget(self.table)
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.button(QDialogButtonBox.Close).setText("关闭")
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.update_roster(roster)

    def update_roster(self, roster: dict) -> None:
        students = roster.get("students", [])
        self.table.setRowCount(len(students))
        for row, student in enumerate(students):
            status = student.get("status", "waiting")
            if status == "completed" and student.get("review_status") == "pending":
                status = "pending"
            status = {"waiting": "roster_waiting", "testing": "roster_testing"}.get(status, status)
            values = (
                str(row + 1),
                student["student_id"],
                student["student_name"],
                ui_text.status_name(status),
            )
            for column, value in enumerate(values):
                self.table.setItem(row, column, QTableWidgetItem(value))
