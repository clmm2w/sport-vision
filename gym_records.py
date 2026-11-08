"""Durable local attempt records for a single gym station."""

import csv
from datetime import datetime
import fcntl
from math import isfinite
import os
from pathlib import Path
import sqlite3

from local_artifacts import atomic_text_output


FINAL_STATUSES = frozenset({
    "completed", "review", "retake", "early_stop", "equipment_interrupted",
})
RECORD_COLUMNS = (
    "attempt_id", "station_id", "student_id", "started_at",
    "elapsed_seconds", "count", "status", "reason",
)


class StationRecords:
    """Own the database for the life of a station process."""

    def __init__(self, path: Path, station_id: str) -> None:
        self.path = path.resolve()
        self.station_id = station_id.strip()
        if not self.station_id:
            raise ValueError("A station ID is required.")
        self._lock = None
        self._db: sqlite3.Connection | None = None

    def __enter__(self) -> "StationRecords":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = self.path.with_name(self.path.name + ".lock").open("ab")
        try:
            try:
                fcntl.flock(self._lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise ValueError(f"Station records already in use: {self.path}") from error

            try:
                descriptor = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            except FileExistsError:
                pass
            else:
                os.close(descriptor)
            self._db = sqlite3.connect(self.path, isolation_level=None)
            self._db.executescript("""
                CREATE TABLE IF NOT EXISTS station (
                    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                    station_id TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS attempts (
                    attempt_id INTEGER PRIMARY KEY,
                    station_id TEXT NOT NULL,
                    student_id TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    elapsed_seconds REAL NOT NULL DEFAULT 0,
                    count INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'running',
                    reason TEXT NOT NULL DEFAULT ''
                );
                CREATE UNIQUE INDEX IF NOT EXISTS one_running_attempt
                    ON attempts (station_id) WHERE status = 'running';
            """)
            self._db.execute("INSERT OR IGNORE INTO station VALUES (1, ?)", (self.station_id,))
            registered, = self._db.execute("SELECT station_id FROM station").fetchone()
            if registered != self.station_id:
                raise ValueError(f"Records file belongs to station {registered}, not {self.station_id}.")
            self._db.execute(
                """UPDATE attempts SET status = 'equipment_interrupted', reason = 'Process interrupted'
                   WHERE station_id = ? AND status = 'running'""",
                (self.station_id,),
            )
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        try:
            if self._db is not None:
                self._db.close()
                self._db = None
        finally:
            if self._lock is not None:
                self._lock.close()
                self._lock = None

    def start(self, student_id: str) -> int:
        student_id = student_id.strip()
        if not student_id:
            raise ValueError("A student ID is required.")
        started_at = datetime.now().astimezone().isoformat(timespec="seconds")
        cursor = self._connection().execute(
            "INSERT INTO attempts (station_id, student_id, started_at) VALUES (?, ?, ?)",
            (self.station_id, student_id, started_at),
        )
        return cursor.lastrowid

    def checkpoint(self, attempt_id: int, count: int, elapsed: float) -> None:
        self._update(attempt_id, count, elapsed, "running", "")

    def finish(self, attempt_id: int, count: int, elapsed: float, status: str, reason: str = "") -> None:
        if status not in FINAL_STATUSES:
            raise ValueError(f"Invalid final attempt status: {status}")
        self._update(attempt_id, count, elapsed, status, reason)

    def _connection(self) -> sqlite3.Connection:
        if self._db is None:
            raise RuntimeError("Station records are closed.")
        return self._db

    def _update(self, attempt_id: int, count: int, elapsed: float, status: str, reason: str) -> None:
        if count < 0 or not isfinite(elapsed) or elapsed < 0:
            raise ValueError("Attempt count and elapsed time must be non-negative.")
        cursor = self._connection().execute(
            """UPDATE attempts SET count = ?, elapsed_seconds = ?, status = ?, reason = ?
               WHERE attempt_id = ? AND station_id = ? AND status = 'running'""",
            (count, round(elapsed, 3), status, reason, attempt_id, self.station_id),
        )
        if cursor.rowcount != 1:
            raise ValueError(f"Attempt {attempt_id} is not running at this station.")


def export_csv(database: Path, output: Path) -> None:
    """Export a read-only snapshot without overwriting an existing file."""
    uri = database.resolve().as_uri() + "?mode=ro"
    connection = sqlite3.connect(uri, uri=True)
    try:
        # Release the read transaction before a slow/full destination can hold
        # up the active station's score checkpoints.
        rows = connection.execute(f"SELECT {', '.join(RECORD_COLUMNS)} FROM attempts ORDER BY attempt_id").fetchall()
    finally:
        connection.close()

    with atomic_text_output(output, encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(RECORD_COLUMNS)
        for row in rows:
            writer.writerow([
                "'" + value if isinstance(value, str) and value.lstrip().startswith(
                    ("=", "+", "-", "@")
                ) else value
                for value in row
            ])
