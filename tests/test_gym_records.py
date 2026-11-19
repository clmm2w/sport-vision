"""Durable score exports release live records and clean up failed artifacts."""

import csv
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
import unittest
from unittest.mock import patch

from sport_vision.storage.gym_records import RECORD_COLUMNS, StationRecords, export_csv


class RecordExportTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.database = self.directory / "attempts.sqlite3"
        self.records = self.enterContext(StationRecords(self.database, "mat-01"))
        for student in ("00123", "-S002"):
            attempt = self.records.start(student)
            self.records.finish(attempt, 3, 60, "completed")
        self.active = self.records.start("ACTIVE")
        self.output = self.directory / "scores.csv"

    def test_slow_export_does_not_hold_the_station_database_read_lock(self):
        entered, resume = Event(), Event()
        actual_writer = csv.writer
        failures = []

        class SlowWriter:
            def __init__(self, stream):
                self.writer = actual_writer(stream)
                self.first = True

            def writerow(self, row):
                if self.first:
                    self.first = False
                    entered.set()
                    if not resume.wait(2):
                        raise RuntimeError("Test export was not resumed")
                self.writer.writerow(row)

        def export():
            try:
                export_csv(self.database, self.output)
            except BaseException as error:
                failures.append(error)

        self.records._db.execute("PRAGMA busy_timeout=20")
        with patch("sport_vision.storage.gym_records.csv.writer", side_effect=SlowWriter):
            thread = Thread(target=export)
            thread.start()
            try:
                self.assertTrue(entered.wait(2))
                self.records.checkpoint(self.active, 4, 12)
            finally:
                resume.set()
                thread.join(timeout=3)
        self.assertFalse(thread.is_alive())
        self.assertEqual(failures, [])
        # Export is a snapshot from before the concurrent checkpoint.
        with self.output.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(rows[-1]["count"], "0")
        self.assertEqual(rows[-1]["status"], "running")
        self.assertEqual(
            self.records._db.execute(
                "SELECT count FROM attempts WHERE attempt_id=?", (self.active,)
            ).fetchone(),
            (4,),
        )

    def test_export_round_trip_preserves_columns_ids_and_all_statuses(self):
        export_csv(self.database, self.output)
        with self.output.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            rows = list(reader)
            self.assertEqual(tuple(reader.fieldnames), RECORD_COLUMNS)
        self.assertEqual([row["student_id"] for row in rows], ["00123", "'-S002", "ACTIVE"])
        self.assertEqual([row["status"] for row in rows], ["completed", "completed", "running"])

    def test_existing_export_is_never_changed(self):
        self.output.write_text("Existing official export")
        with self.assertRaises(FileExistsError):
            export_csv(self.database, self.output)
        self.assertEqual(self.output.read_text(), "Existing official export")

    def test_export_failure_removes_only_the_file_created_by_this_call(self):
        actual_writer = csv.writer

        class FullDiskWriter:
            def __init__(self, stream):
                self.writer = actual_writer(stream)
                self.first = True

            def writerow(self, row):
                if not self.first:
                    raise OSError("No space left on device")
                self.first = False
                self.writer.writerow(row)

        with patch("sport_vision.storage.gym_records.csv.writer", side_effect=FullDiskWriter):
            with self.assertRaisesRegex(OSError, "No space"):
                export_csv(self.database, self.output)
        self.assertFalse(self.output.exists())
        # The source database and a later retry remain usable.
        self.records.checkpoint(self.active, 2, 8)
        export_csv(self.database, self.output)
        self.assertTrue(self.output.is_file())

    @unittest.skipIf(os.name == "nt", "POSIX modes are not Windows ACLs")
    def test_new_export_is_private_even_with_permissive_umask(self):
        previous = os.umask(0)
        try:
            export_csv(self.database, self.output)
        finally:
            os.umask(previous)
        self.assertEqual(self.output.stat().st_mode & 0o777, 0o600)
