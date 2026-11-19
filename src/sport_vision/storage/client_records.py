"""客户端测试记录、检查点与人工复核的持久化。"""

from contextlib import contextmanager
import csv
from datetime import datetime, timedelta, timezone
import json
from math import isfinite
from pathlib import Path
import sqlite3
from typing import Any, Iterator
from uuid import uuid4

from sport_vision.common.local_artifacts import atomic_text_output
from sport_vision.common.ui_text import status_name


_LOCAL_TIMEZONE = timezone(timedelta(hours=8))
_CSV_COLUMNS = (
    "测试编号",
    "学生编号",
    "姓名",
    "项目",
    "设备",
    "准备时间",
    "开始时间",
    "结束时间",
    "机器次数",
    "人工确认次数",
    "用时（秒）",
    "结束原因",
    "复核状态",
    "复核原因",
    "录像路径",
    "录像状态",
    "录像错误",
    "重测原记录",
    "人工备注",
    "组编号",
    "机位",
    "班级",
)
_EXERCISE_NAMES = {"situp": "仰卧起坐", "pullup": "引体向上"}


def _now() -> str:
    return datetime.now(_LOCAL_TIMEZONE).isoformat(timespec="milliseconds")


def _score(count: int | None, elapsed: float, started: bool) -> tuple[int | None, float]:
    if count is not None and (isinstance(count, bool) or not isinstance(count, int) or count < 0):
        raise ValueError("测试次数必须是非负整数。")
    if not isfinite(elapsed) or elapsed < 0:
        raise ValueError("测试用时必须是非负有限数值。")
    if not started and count not in (None, 0):
        raise ValueError("尚未开测，不能保存有效次数。")
    return (0 if count is None else count) if started else None, round(elapsed, 3)


def class_attempt_status(record: dict[str, Any] | None) -> str:
    """按最新测试结果计算名单进度，待人工确认与未完成测试分别保留。"""
    if record is None:
        return "waiting"
    if not record["finished_at"]:
        return "testing"
    if not record["started_at"] or record["review_status"] == "retake":
        return "retake"
    if record["review_status"] == "confirmed":
        return "completed"
    normal_end = "released" if record.get("exercise") == "pullup" else "completed"
    if record["end_reason"] != normal_end:
        return "retake"
    return "completed"


class ClientRecords:
    """每次操作使用独立连接，允许界面、测试和导出线程共享实例。"""

    def __init__(self, path: Path) -> None:
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.executescript("""
                CREATE TABLE IF NOT EXISTS client_attempts (
                    attempt_id TEXT PRIMARY KEY,
                    student_id TEXT NOT NULL,
                    student_name TEXT NOT NULL,
                    exercise TEXT NOT NULL,
                    device_name TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    started_at TEXT,
                    finished_at TEXT,
                    count INTEGER,
                    elapsed REAL NOT NULL DEFAULT 0,
                    end_reason TEXT NOT NULL DEFAULT '',
                    review_reasons TEXT NOT NULL DEFAULT '[]',
                    video_path TEXT,
                    video_error TEXT NOT NULL DEFAULT '',
                    recording_enabled INTEGER NOT NULL,
                    phase TEXT NOT NULL DEFAULT 'prep',
                    review_status TEXT NOT NULL DEFAULT 'pending',
                    confirmed_count INTEGER,
                    retry_of TEXT REFERENCES client_attempts(attempt_id)
                );
                CREATE INDEX IF NOT EXISTS client_attempts_created_at
                    ON client_attempts(created_at);
                CREATE TABLE IF NOT EXISTS client_reviews (
                    id INTEGER PRIMARY KEY,
                    attempt_id TEXT NOT NULL REFERENCES client_attempts(attempt_id),
                    created_at TEXT NOT NULL,
                    count INTEGER,
                    note TEXT NOT NULL,
                    decision TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS client_classes (
                    class_id TEXT PRIMARY KEY,
                    class_name TEXT NOT NULL UNIQUE,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS client_class_students (
                    class_id TEXT NOT NULL REFERENCES client_classes(class_id),
                    student_id TEXT NOT NULL,
                    student_name TEXT NOT NULL,
                    position INTEGER NOT NULL,
                    PRIMARY KEY (class_id, student_id),
                    UNIQUE (class_id, position)
                );
            """)
            # Serialize additive migrations: live counting and history queries
            # may construct repositories concurrently on the same database.
            connection.execute("BEGIN IMMEDIATE")
            columns = {
                row["name"] for row in connection.execute("PRAGMA table_info(client_attempts)")
            }
            for column in ("group_id", "station_id", "class_id"):
                if column not in columns:
                    connection.execute(f"ALTER TABLE client_attempts ADD COLUMN {column} TEXT")
            connection.execute(
                "CREATE INDEX IF NOT EXISTS client_attempts_group ON client_attempts(group_id)"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS client_attempts_class_student "
                "ON client_attempts(class_id, student_id)"
            )

    @contextmanager
    def _connection(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        try:
            if write:
                connection.execute("BEGIN IMMEDIATE")
            with connection:
                yield connection
        finally:
            connection.close()

    @staticmethod
    def _get(connection: sqlite3.Connection, attempt_id: str) -> dict[str, Any]:
        row = connection.execute(
            "SELECT * FROM client_attempts WHERE attempt_id = ?", (attempt_id,)
        ).fetchone()
        if row is None:
            raise ValueError("未找到这条测试记录。")
        result = dict(row)
        result["class_name"] = ""
        if result.get("class_id"):
            class_row = connection.execute(
                "SELECT class_name FROM client_classes WHERE class_id=?", (result["class_id"],)
            ).fetchone()
            if class_row:
                result["class_name"] = class_row["class_name"]
        result["recording_enabled"] = bool(result["recording_enabled"])
        result["review_reasons"] = json.loads(result["review_reasons"])
        result["history"] = [
            dict(review)
            for review in connection.execute(
                "SELECT created_at, count, note, decision FROM client_reviews "
                "WHERE attempt_id = ? ORDER BY id",
                (attempt_id,),
            )
        ]
        return result

    def create_attempt(
        self,
        exercise: str,
        student_id: str = "",
        student_name: str = "",
        device_name: str = "",
        retry_of: str | None = None,
        recording_enabled: bool = True,
        *,
        class_id: str | None = None,
    ) -> dict[str, Any]:
        if not exercise.strip():
            raise ValueError("请选择测试项目。")
        attempt_id = uuid4().hex
        student_id = student_id.strip() or f"匿名-{attempt_id[:8]}"
        with self._connection(write=True) as connection:
            if retry_of:
                previous = self._get(connection, retry_of)
                if not previous["finished_at"]:
                    raise ValueError("请先结束原测试，再建立重测记录。")
                if previous.get("class_id"):
                    if class_id and class_id != previous["class_id"]:
                        raise ValueError("班级重测必须保留原班级。")
                    if student_id != previous["student_id"] or exercise != previous["exercise"]:
                        raise ValueError("班级重测必须保留原学生编号和测试项目。")
                    class_id = previous["class_id"]
                    student_name = previous["student_name"]
                    latest = connection.execute(
                        "SELECT finished_at FROM client_attempts WHERE class_id=? AND student_id=? AND exercise=? "
                        "ORDER BY rowid DESC LIMIT 1",
                        (class_id, student_id, exercise),
                    ).fetchone()
                    if latest and not latest["finished_at"]:
                        raise ValueError("该学生正在测试，请先结束并保存已有轮次。")
            if class_id:
                member = connection.execute(
                    "SELECT student_name FROM client_class_students WHERE class_id=? AND student_id=?",
                    (class_id, student_id),
                ).fetchone()
                if member is None:
                    raise ValueError("学生不在所选班级名单中，请重新选择。")
                student_name = member["student_name"]
                latest = connection.execute(
                    "SELECT * FROM client_attempts WHERE class_id=? AND student_id=? AND exercise=? "
                    "ORDER BY rowid DESC LIMIT 1",
                    (class_id, student_id, exercise),
                ).fetchone()
                status = class_attempt_status(dict(latest) if latest else None)
                if status == "testing" or (status == "completed" and not retry_of):
                    raise ValueError("该学生正在测试或已完成；需要重测时请先标记重测。")
                if latest:
                    retry_of = latest["attempt_id"]
            connection.execute(
                """INSERT INTO client_attempts (
                    attempt_id, student_id, student_name, exercise, device_name,
                    created_at, retry_of, recording_enabled, class_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    attempt_id,
                    student_id,
                    student_name.strip(),
                    exercise.strip(),
                    device_name.strip(),
                    _now(),
                    retry_of,
                    int(recording_enabled),
                    class_id,
                ),
            )
            return self._get(connection, attempt_id)

    def checkpoint(
        self,
        attempt_id: str,
        *,
        count: int | None,
        elapsed: float,
        started: bool,
        phase: str,
        review_reasons: list[str],
        shared_started_at: str | None = None,
    ) -> None:
        count, elapsed = _score(count, elapsed, started)
        with self._connection(write=True) as connection:
            record = self._get(connection, attempt_id)
            if record["finished_at"]:
                raise ValueError("本轮已结束，不能继续写入计数。")
            connection.execute(
                """UPDATE client_attempts SET count=?, elapsed=?, phase=?, review_reasons=?,
                    started_at=COALESCE(started_at, ?) WHERE attempt_id=?""",
                (
                    count,
                    elapsed,
                    phase,
                    json.dumps(review_reasons, ensure_ascii=False),
                    (shared_started_at or _now()) if started else None,
                    attempt_id,
                ),
            )

    def finish(
        self,
        attempt_id: str,
        *,
        count: int | None,
        elapsed: float,
        started: bool,
        end_reason: str,
        review_reasons: list[str],
        video_path: str | None,
        video_error: str,
        recording_enabled: bool,
        shared_started_at: str | None = None,
    ) -> dict[str, Any]:
        count, elapsed = _score(count, elapsed, started)
        if not end_reason:
            raise ValueError("请记录本轮结束原因。")
        values = {
            "count": count,
            "elapsed": elapsed,
            "end_reason": end_reason,
            "review_reasons": list(review_reasons),
            "video_path": str(video_path) if video_path else None,
            "video_error": video_error,
            "recording_enabled": bool(recording_enabled),
        }
        with self._connection(write=True) as connection:
            record = self._get(connection, attempt_id)
            if record["finished_at"]:
                if all(record[key] == value for key, value in values.items()):
                    return record
                raise ValueError("本轮已结束，机器原始结果不能覆盖。")
            timestamp = _now()
            connection.execute(
                """UPDATE client_attempts SET count=?, elapsed=?, end_reason=?, review_reasons=?,
                    video_path=?, video_error=?, recording_enabled=?, phase='finished',
                    finished_at=?, started_at=? WHERE attempt_id=?""",
                (
                    count,
                    elapsed,
                    end_reason,
                    json.dumps(review_reasons, ensure_ascii=False),
                    values["video_path"],
                    video_error,
                    int(recording_enabled),
                    timestamp,
                    (record["started_at"] or shared_started_at or timestamp) if started else None,
                    attempt_id,
                ),
            )
            return self._get(connection, attempt_id)

    def get(self, attempt_id: str) -> dict[str, Any]:
        with self._connection() as connection:
            connection.execute("BEGIN")
            return self._get(connection, attempt_id)

    def create_group(
        self,
        students: list[dict[str, Any]],
        *,
        recording_enabled: bool = True,
        class_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """原子分配一至四个机位，名单模式不得制造匿名学生或重复成绩。"""
        stations = [str(row.get("station_id")) for row in students]
        if (
            not 1 <= len(students) <= 4
            or len(set(stations)) != len(stations)
            or not set(stations) <= {"1", "2", "3", "4"}
        ):
            raise ValueError("同步测试需要一至四个独立机位。")
        identifiers = [str(row.get("student_id", "")).strip() for row in students]
        if class_id and (not all(identifiers) or len(set(identifiers)) != len(identifiers)):
            raise ValueError("班级测试的学生编号不能为空或重复。")
        group_id, created_at = uuid4().hex, _now()
        results = []
        with self._connection(write=True) as connection:
            for student in students:
                attempt_id = uuid4().hex
                student_id = str(student.get("student_id", "")).strip()
                student_name = str(student.get("student_name", "")).strip()
                retry_of = None
                if class_id:
                    member = connection.execute(
                        "SELECT student_name FROM client_class_students "
                        "WHERE class_id=? AND student_id=?",
                        (class_id, student_id),
                    ).fetchone()
                    if member is None:
                        raise ValueError("学生不在所选班级名单中，请重新加载分组。")
                    student_name = member["student_name"]
                    previous = connection.execute(
                        "SELECT * FROM client_attempts WHERE class_id=? AND student_id=? AND exercise='situp' "
                        "ORDER BY rowid DESC LIMIT 1",
                        (class_id, student_id),
                    ).fetchone()
                    status = class_attempt_status(dict(previous) if previous else None)
                    if status in {"testing", "completed"}:
                        raise ValueError(
                            "该学生正在测试或已完成，请刷新名单；需要重测时先标记重测。"
                        )
                    if previous:
                        retry_of = previous["attempt_id"]
                connection.execute(
                    """INSERT INTO client_attempts (
                        attempt_id,student_id,student_name,exercise,device_name,created_at,
                        recording_enabled,group_id,station_id,class_id,retry_of
                    ) VALUES (?,?,?,'situp',?,?,?,?,?,?,?)""",
                    (
                        attempt_id,
                        student_id or f"匿名-{attempt_id[:8]}",
                        student_name,
                        str(student.get("device_name", "")),
                        created_at,
                        int(recording_enabled),
                        group_id,
                        str(student["station_id"]),
                        class_id,
                        retry_of,
                    ),
                )
                results.append(self._get(connection, attempt_id))
        return results

    def attach_video(self, attempt_id: str, path: str, error: str = "") -> None:
        """尽早绑定进行中的原录像，进程中断后仍可找到文件。"""
        if not str(path).strip():
            raise ValueError("请提供本轮录像路径。")
        with self._connection(write=True) as connection:
            record = self._get(connection, attempt_id)
            if record["finished_at"]:
                raise ValueError("本轮已结束，不能更改原录像路径。")
            connection.execute(
                "UPDATE client_attempts SET video_path=?, video_error=? WHERE attempt_id=?",
                (str(path), error, attempt_id),
            )

    def list_attempts(
        self,
        date_from: str = "",
        date_to: str = "",
        exercise: str = "",
        query: str = "",
        group_id: str = "",
        class_id: str = "",
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        parameters: list[str] = []
        for value, operator in ((date_from, ">="), (date_to, "<=")):
            if value:
                try:
                    datetime.strptime(value, "%Y-%m-%d")
                except ValueError as error:
                    raise ValueError("查询日期应使用年-月-日格式。") from error
                clauses.append(f"substr(created_at, 1, 10) {operator} ?")
                parameters.append(value)
        if exercise:
            clauses.append("exercise = ?")
            parameters.append(exercise)
        if query.strip():
            clauses.append(
                "(instr(student_id, ?) > 0 OR instr(student_name, ?) > 0 OR instr(COALESCE(group_id,''), ?) > 0)"
            )
            parameters.extend([query.strip()] * 3)
        if group_id:
            clauses.append("group_id = ?")
            parameters.append(group_id)
        if class_id:
            clauses.append("class_id = ?")
            parameters.append(class_id)
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        with self._connection() as connection:
            # A read transaction keeps the list and its review history in one snapshot.
            connection.execute("BEGIN")
            rows = connection.execute(
                "SELECT attempt_id FROM client_attempts"
                + where
                + " ORDER BY created_at DESC, rowid DESC",
                parameters,
            ).fetchall()
            return [self._get(connection, row["attempt_id"]) for row in rows]

    def review(
        self, attempt_id: str, count: int | None, note: str = "", decision: str = "confirmed"
    ) -> dict[str, Any]:
        if decision not in {"confirmed", "retake"}:
            raise ValueError("请选择确认结果或需要重测。")
        if count is not None and (
            isinstance(count, bool) or not isinstance(count, int) or count < 0
        ):
            raise ValueError("人工确认次数必须是非负整数。")
        note = note.strip()
        with self._connection(write=True) as connection:
            record = self._get(connection, attempt_id)
            if not record["finished_at"]:
                raise ValueError("请先结束本轮测试，再确认结果。")
            if not record["started_at"] and count is not None:
                raise ValueError("本轮尚未开测，不能确认有效成绩。")
            changed_review = bool(record["history"]) and count != record["confirmed_count"]
            if (count != record["count"] or changed_review) and not note:
                raise ValueError("修改次数时请填写原因。")
            connection.execute(
                "INSERT INTO client_reviews (attempt_id, created_at, count, note, decision) "
                "VALUES (?, ?, ?, ?, ?)",
                (attempt_id, _now(), count, note, decision),
            )
            connection.execute(
                "UPDATE client_attempts SET confirmed_count=?, review_status=? WHERE attempt_id=?",
                (count, decision, attempt_id),
            )
            return self._get(connection, attempt_id)

    def mark_interrupted(self) -> int:
        with self._connection(write=True) as connection:
            rows = connection.execute(
                "SELECT attempt_id, review_reasons, video_path, video_error, recording_enabled "
                "FROM client_attempts WHERE finished_at IS NULL"
            ).fetchall()
            for row in rows:
                reasons = json.loads(row["review_reasons"])
                reason = "程序中断，请复核或重测。"
                if reason not in reasons:
                    reasons.append(reason)
                video_error = row["video_error"]
                if row["recording_enabled"] and row["video_path"] and not video_error:
                    video_error = "程序中断，录像未正常收尾，请检查文件后复核。"
                connection.execute(
                    """UPDATE client_attempts SET phase='finished', finished_at=?,
                        end_reason='equipment_interrupted', review_reasons=?, video_error=?
                        WHERE attempt_id=?""",
                    (
                        _now(),
                        json.dumps(reasons, ensure_ascii=False),
                        video_error,
                        row["attempt_id"],
                    ),
                )
            return len(rows)

    def export_csv(self, path: Path, filters: dict[str, Any] | None = None) -> None:
        # Materialize before writing so slow storage cannot hold up live checkpoints.
        records = self.list_attempts(**(filters or {}))
        with atomic_text_output(Path(path), encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(_CSV_COLUMNS)
            for record in records:
                if not record["recording_enabled"]:
                    video_status = "未开启"
                elif record["video_error"]:
                    video_status = "保存失败"
                elif not record["finished_at"]:
                    video_status = "录像中" if record["video_path"] else "准备中"
                else:
                    video_status = "已保存" if record["video_path"] else "无录像"
                row = (
                    record["attempt_id"],
                    record["student_id"],
                    record["student_name"],
                    _EXERCISE_NAMES.get(record["exercise"], record["exercise"]),
                    record["device_name"],
                    record["created_at"],
                    record["started_at"],
                    record["finished_at"],
                    record["count"],
                    record["confirmed_count"],
                    record["elapsed"],
                    status_name(record["end_reason"]),
                    status_name(record["review_status"]),
                    "；".join(record["review_reasons"]),
                    record["video_path"],
                    video_status,
                    record["video_error"],
                    record["retry_of"],
                    "；".join(entry["note"] for entry in record["history"] if entry["note"]),
                    record.get("group_id"),
                    record.get("station_id"),
                    record.get("class_name", ""),
                )
                writer.writerow(
                    [
                        "'" + value
                        if isinstance(value, str)
                        and value.lstrip().startswith(("=", "+", "-", "@"))
                        else value
                        for value in row
                    ]
                )
