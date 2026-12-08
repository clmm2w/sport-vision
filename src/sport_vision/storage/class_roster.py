"""班级名单导入与基于原始测试记录的持久化进度。"""

import csv
from io import StringIO
from pathlib import Path
from typing import Any
from uuid import uuid4

from sport_vision.common.ui_text import EXERCISE_NAMES
from sport_vision.storage.client_records import ClientRecords, _now, class_attempt_status


def _validated_students(students: list[dict[str, Any]]) -> list[dict[str, str]]:
    if not students:
        raise ValueError("名单为空，请至少填写一名学生。")
    validated = []
    seen: set[tuple[str, str]] = set()
    for index, student in enumerate(students, 2):
        values = {}
        for key, label in (
            ("class_name", "班级"),
            ("student_id", "学生编号"),
            ("student_name", "姓名"),
        ):
            value = student.get(key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"名单第 {index} 行的{label}不能为空。")
            values[key] = value.strip()
        identity = values["class_name"], values["student_id"]
        if identity in seen:
            raise ValueError(f"名单第 {index} 行的学生编号重复，请检查同班学生编号。")
        seen.add(identity)
        validated.append(values)
    return validated


def parse_roster(path: Path, class_name: str = "") -> list[dict[str, str]]:
    """读取 Excel 可导出的中文 CSV；编号始终按文本保存。"""
    path = Path(path)
    if path.suffix.lower() != ".csv":
        raise ValueError("请选择 CSV 名单；Excel 表格请先另存为 CSV 文件。")
    try:
        content = path.read_bytes()
    except OSError as error:
        raise ValueError("无法读取名单，请检查文件是否存在以及是否有读取权限。") from error
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            text = content.decode("gb18030")
        except UnicodeDecodeError as error:
            raise ValueError("无法识别名单编码，请保存为 UTF-8 CSV 后重新导入。") from error
    try:
        reader = csv.DictReader(StringIO(text, newline=""), strict=True)
        if not reader.fieldnames:
            raise ValueError("名单为空，请填写学生编号和姓名。")
        fields = [field.strip() for field in reader.fieldnames]
        if len(fields) != len(set(fields)):
            raise ValueError("名单表头重复，请保留一列学生编号和一列姓名。")
        reader.fieldnames = fields
        identifiers = [field for field in ("学生编号", "学号") if field in fields]
        if len(identifiers) != 1 or "姓名" not in fields:
            raise ValueError("名单需要“学生编号”（或“学号”）和“姓名”两列，可增加“班级”列。")
        result = []
        for row in reader:
            if None in row:
                raise ValueError(f"名单第 {reader.line_num} 行的列数与表头不一致。")
            if not any(str(value or "").strip() for value in row.values()):
                continue
            result.append(
                {
                    "class_name": row.get("班级") if "班级" in fields else class_name or path.stem,
                    "student_id": row.get(identifiers[0]),
                    "student_name": row.get("姓名"),
                }
            )
    except csv.Error as error:
        raise ValueError("名单 CSV 格式错误，请检查引号、逗号或重新另存为 CSV。") from error
    return _validated_students(result)


class ClassRoster:
    """班级名单与成绩共用 SQLite 事务，不以界面游标判断是否完成。"""

    def __init__(self, path: Path) -> None:
        self.records = ClientRecords(path)

    def import_students(self, students: list[dict[str, Any]]) -> list[dict[str, Any]]:
        validated = _validated_students(students)
        classes: dict[str, list[dict[str, str]]] = {}
        for student in validated:
            classes.setdefault(student["class_name"], []).append(student)
        identifiers = []
        with self.records._connection(write=True) as connection:
            for name, members in classes.items():
                if connection.execute(
                    "SELECT 1 FROM client_classes WHERE class_name=?", (name,)
                ).fetchone():
                    raise ValueError(f"班级“{name}”已存在，本次未导入；请修改名单中的班级名称。")
                class_id = uuid4().hex
                connection.execute(
                    "INSERT INTO client_classes (class_id,class_name,created_at) VALUES (?,?,?)",
                    (class_id, name, _now()),
                )
                connection.executemany(
                    "INSERT INTO client_class_students "
                    "(class_id,student_id,student_name,position) VALUES (?,?,?,?)",
                    [
                        (class_id, row["student_id"], row["student_name"], position)
                        for position, row in enumerate(members)
                    ],
                )
                identifiers.append(class_id)
        return [self.get_class(class_id) for class_id in identifiers]

    def list_classes(self) -> list[dict[str, Any]]:
        with self.records._connection() as connection:
            identifiers = [
                row["class_id"]
                for row in connection.execute("SELECT class_id FROM client_classes ORDER BY rowid")
            ]
        return [self.get_class(class_id) for class_id in identifiers]

    def get_class(self, class_id: str, exercise: str = "situp") -> dict[str, Any]:
        if exercise not in EXERCISE_NAMES:
            raise ValueError("请选择有效的测试项目。")
        with self.records._connection() as connection:
            connection.execute("BEGIN")
            row = connection.execute(
                "SELECT * FROM client_classes WHERE class_id=?", (class_id,)
            ).fetchone()
            if row is None:
                raise ValueError("未找到所选班级，请重新选择。")
            result = dict(row)
            members = connection.execute(
                "SELECT s.*, a.exercise, a.attempt_id, a.finished_at, a.started_at, a.end_reason, "
                "a.review_status, a.count, a.confirmed_count, a.group_id, a.station_id "
                "FROM client_class_students s LEFT JOIN client_attempts a "
                "ON a.rowid=(SELECT rowid FROM client_attempts "
                "WHERE class_id=s.class_id AND student_id=s.student_id AND exercise=? "
                "ORDER BY rowid DESC LIMIT 1) "
                "WHERE s.class_id=? ORDER BY s.position",
                (exercise, class_id),
            ).fetchall()
        students = []
        for member in members:
            student = dict(member)
            student["status"] = class_attempt_status(student if student["attempt_id"] else None)
            students.append(student)
        result["students"] = students
        result["exercise"] = exercise
        result["total"] = len(students)
        for status in ("completed", "testing", "retake", "waiting"):
            result[status] = sum(student["status"] == status for student in students)
        result["pending"] = result["waiting"] + result["testing"]
        result["confirmed"] = sum(
            student["status"] == "completed" and student["review_status"] == "confirmed"
            for student in students
        )
        return result

    def next_students(self, class_id: str, exercise: str = "situp") -> list[dict[str, Any]]:
        group = self.get_class(class_id, exercise)
        if group["testing"]:
            raise ValueError("班级仍有未结束的测试，请先结束并保存本组记录。")
        waiting = [row for row in group["students"] if row["status"] == "waiting"]
        retakes = [row for row in group["students"] if row["status"] == "retake"]
        return (waiting + retakes)[:4]

    def request_retake(self, attempt_id: str) -> dict[str, Any]:
        """从任意历史轮次安排该学生重测，复核追加到最新轮次。"""
        with self.records._connection(write=True) as connection:
            selected = self.records._get(connection, attempt_id)
            if not selected.get("class_id"):
                raise ValueError("这条记录不属于班级名单，请使用单人重新测试。")
            latest = connection.execute(
                "SELECT attempt_id FROM client_attempts WHERE class_id=? AND student_id=? AND exercise=? "
                "ORDER BY rowid DESC LIMIT 1",
                (selected["class_id"], selected["student_id"], selected["exercise"]),
            ).fetchone()
            record = self.records._get(connection, latest["attempt_id"])
            if not record["finished_at"]:
                raise ValueError("该学生正在测试，请先结束并保存已有轮次。")
            count = record["confirmed_count"]
            if count is None:
                count = record["count"]
            connection.execute(
                "INSERT INTO client_reviews (attempt_id, created_at, count, note, decision) "
                "VALUES (?, ?, ?, ?, 'retake')",
                (record["attempt_id"], _now(), count, "老师从测试记录安排重测"),
            )
            connection.execute(
                "UPDATE client_attempts SET confirmed_count=?, review_status='retake' "
                "WHERE attempt_id=?",
                (count, record["attempt_id"]),
            )
            return self.records._get(connection, record["attempt_id"])
