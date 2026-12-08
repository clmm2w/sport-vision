"""客户端原始结果、崩溃恢复、复核与导出的回归测试。"""

from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
import unittest
from unittest.mock import patch

from sport_vision.storage.client_records import ClientRecords


class ClientRecordsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.directory / "client.sqlite3"
        self.records = ClientRecords(self.path)

    def finish(self, attempt_id: str, count: int | None = 3, **overrides) -> dict:
        values = dict(
            count=count,
            elapsed=60,
            started=count is not None,
            end_reason="completed",
            review_reasons=[],
            video_path=None,
            video_error="",
            recording_enabled=True,
        )
        values.update(overrides)
        return self.records.finish(attempt_id, **values)

    def test_unstarted_is_blank_and_normal_zero_is_a_real_score(self) -> None:
        unstarted = self.records.create_attempt("situp")
        self.assertTrue(unstarted["student_id"].startswith("匿名-"))
        self.assertTrue(unstarted["created_at"].endswith("+08:00"))
        self.records.checkpoint(
            unstarted["attempt_id"],
            count=0,
            elapsed=0,
            started=False,
            phase="prep",
            review_reasons=[],
        )
        result = self.finish(unstarted["attempt_id"], count=0, started=False, end_reason="manual")
        self.assertIsNone(result["count"])
        self.assertIsNone(result["started_at"])
        with self.assertRaisesRegex(ValueError, "尚未开测"):
            self.records.review(unstarted["attempt_id"], 0)

        zero = self.records.create_attempt("pullup", "001")
        result = self.finish(zero["attempt_id"], count=0)
        self.assertEqual(result["count"], 0)
        self.assertIsNotNone(result["started_at"])
        self.assertEqual(self.records.review(zero["attempt_id"], 0)["review_status"], "confirmed")

    def test_machine_result_immutable_and_all_review_revisions_preserved(self) -> None:
        attempt = self.records.create_attempt("situp", "001", "小明")
        attempt_id = attempt["attempt_id"]
        self.finish(attempt_id)
        with self.assertRaisesRegex(ValueError, "填写原因"):
            self.records.review(attempt_id, 4)
        result = self.records.review(attempt_id, 4, "回放确认最后一次有效")
        with self.assertRaisesRegex(ValueError, "填写原因"):
            self.records.review(attempt_id, 3)
        result = self.records.review(attempt_id, 3, "再次回看确认")
        self.assertEqual(result["count"], 3)
        self.assertEqual(result["confirmed_count"], 3)
        self.assertEqual([item["count"] for item in result["history"]], [4, 3])
        self.assertEqual(len(ClientRecords(self.path).get(attempt_id)["history"]), 2)
        with self.assertRaisesRegex(ValueError, "不能覆盖"):
            self.finish(attempt_id, count=99)
        with self.assertRaisesRegex(ValueError, "已结束"):
            self.records.checkpoint(
                attempt_id, count=99, elapsed=60, started=True, phase="running", review_reasons=[]
            )

    def test_unstarted_final_result_clears_a_provisional_started_checkpoint(self) -> None:
        attempt_id = self.records.create_attempt("situp", "001")["attempt_id"]
        scheduled_at = "2026-11-09T14:47:50.794+08:00"
        self.records.checkpoint(
            attempt_id,
            count=0,
            elapsed=0.1,
            started=True,
            phase="running",
            review_reasons=[],
            shared_started_at=scheduled_at,
        )
        self.assertEqual(self.records.get(attempt_id)["started_at"], scheduled_at)
        result = self.finish(
            attempt_id,
            count=None,
            elapsed=0,
            started=False,
            end_reason="early_stop",
            review_reasons=["运动员就位失效，本组未开测"],
        )
        self.assertIsNone(result["count"])
        self.assertIsNone(result["started_at"])
        with self.assertRaisesRegex(ValueError, "尚未开测"):
            self.records.review(attempt_id, 0)

    def test_started_interruption_retains_original_checkpoint_start_and_score(self) -> None:
        attempt_id = self.records.create_attempt("situp", "001")["attempt_id"]
        started_at = "2026-11-09T14:47:50.794+08:00"
        self.records.checkpoint(
            attempt_id,
            count=3,
            elapsed=5,
            started=True,
            phase="running",
            review_reasons=[],
            shared_started_at=started_at,
        )
        result = self.finish(
            attempt_id,
            count=3,
            elapsed=5,
            started=True,
            end_reason="equipment_interrupted",
            shared_started_at="2026-11-09T14:47:51.794+08:00",
        )
        self.assertEqual(result["started_at"], started_at)
        self.assertEqual(result["count"], 3)

    def test_retake_links_new_attempt_without_overwriting_original(self) -> None:
        original = self.records.create_attempt("pullup", "009")
        with self.assertRaisesRegex(ValueError, "先结束"):
            self.records.create_attempt("pullup", "009", retry_of=original["attempt_id"])
        self.finish(original["attempt_id"], end_reason="equipment_interrupted")
        self.records.review(original["attempt_id"], 3, "画面中断", "retake")
        retry = self.records.create_attempt("pullup", "009", retry_of=original["attempt_id"])
        self.assertNotEqual(retry["attempt_id"], original["attempt_id"])
        self.assertEqual(retry["retry_of"], original["attempt_id"])
        self.assertEqual(self.records.get(original["attempt_id"])["count"], 3)

    def test_interruption_recovery_keeps_checkpoint_and_does_not_run_on_construction(self) -> None:
        active = self.records.create_attempt("situp")["attempt_id"]
        waiting = self.records.create_attempt("pullup")["attempt_id"]
        done = self.records.create_attempt("situp")["attempt_id"]
        self.records.checkpoint(
            active,
            count=7,
            elapsed=31.2,
            started=True,
            phase="running",
            review_reasons=["人物短暂遮挡"],
        )
        self.finish(done, count=8)
        reopened = ClientRecords(self.path)
        self.assertIsNone(reopened.get(active)["finished_at"])
        self.assertEqual(reopened.mark_interrupted(), 2)
        result = reopened.get(active)
        self.assertEqual((result["count"], result["elapsed"]), (7, 31.2))
        self.assertEqual(result["review_status"], "pending")
        self.assertEqual(result["end_reason"], "equipment_interrupted")
        self.assertIn("人物短暂遮挡", result["review_reasons"])
        self.assertIsNone(reopened.get(waiting)["count"])
        self.assertEqual(reopened.get(done)["end_reason"], "completed")
        self.assertEqual(reopened.mark_interrupted(), 0)

    def test_recording_path_survives_process_interruption_and_export_never_claims_early_success(
        self,
    ) -> None:
        attempt_id = self.records.create_attempt("situp")["attempt_id"]
        video_path = str(self.directory / attempt_id / "original.mp4")
        self.records.attach_video(attempt_id, video_path)
        self.records.checkpoint(
            attempt_id, count=4, elapsed=20, started=True, phase="running", review_reasons=[]
        )
        output = self.directory / "进行中.csv"
        self.records.export_csv(output)
        with output.open(encoding="utf-8-sig", newline="") as stream:
            self.assertEqual(list(csv.DictReader(stream))[0]["录像状态"], "录像中")
        self.assertEqual(ClientRecords(self.path).mark_interrupted(), 1)
        record = self.records.get(attempt_id)
        self.assertEqual(record["count"], 4)
        self.assertEqual(record["video_path"], video_path)
        self.assertIn("录像未正常收尾", record["video_error"])
        with self.assertRaisesRegex(ValueError, "已结束"):
            self.records.attach_video(attempt_id, "different.mp4")

    def test_shared_instance_supports_concurrent_checkpoint_and_review_threads(self) -> None:
        active = self.records.create_attempt("situp")["attempt_id"]
        done = self.records.create_attempt("pullup")["attempt_id"]
        self.finish(done)

        def update(index: int) -> None:
            self.records.checkpoint(
                active, count=index, elapsed=index, started=True, phase="running", review_reasons=[]
            )
            self.records.review(done, 3, f"复核 {index}")

        with ThreadPoolExecutor(max_workers=6) as executor:
            list(executor.map(update, range(20)))
        self.assertEqual(len(self.records.get(done)["history"]), 20)
        self.assertIsNotNone(self.records.get(active)["count"])

    def test_video_failure_retains_count_and_retry_of_finish_is_idempotent(self) -> None:
        attempt_id = self.records.create_attempt("pullup")["attempt_id"]
        result = self.finish(attempt_id, video_error="录像写入失败")
        self.assertEqual(result["count"], 3)
        self.assertEqual(result["video_error"], "录像写入失败")
        self.assertEqual(self.finish(attempt_id, video_error="录像写入失败"), result)

    def test_filters_and_csv_preserve_nullable_score_and_escape_formulas(self) -> None:
        first = self.records.create_attempt("situp", "=SUM(A1)", "小明")
        self.finish(first["attempt_id"], count=None, started=False, end_reason="manual")
        second = self.records.create_attempt("pullup", "002", "小红")
        self.finish(second["attempt_id"], count=0)
        date = first["created_at"][:10]
        filtered = self.records.list_attempts(
            date_from=date, date_to=date, exercise="situp", query="小明"
        )
        self.assertEqual([item["attempt_id"] for item in filtered], [first["attempt_id"]])
        output = self.directory / "成绩.csv"
        self.records.export_csv(output)
        with output.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(rows[0]["机器次数"], "0")
        self.assertEqual(rows[1]["机器次数"], "")
        self.assertEqual(rows[1]["学生编号"], "'=SUM(A1)")
        self.assertEqual(rows[0]["项目"], "引体向上")
        with self.assertRaises(FileExistsError):
            self.records.export_csv(output)

    def test_jump_rope_export_includes_reviewed_count_and_video(self) -> None:
        previous = self.records.create_attempt("situp", "001", "小明")
        self.finish(previous["attempt_id"], count=12)
        attempt_id = self.records.create_attempt("jump_rope", "001", "小明")["attempt_id"]
        video = str(self.directory / "original.mp4")
        self.finish(
            attempt_id, count=15, review_reasons=["一次跳跃出现多个过绳信号"], video_path=video
        )
        reopened = ClientRecords(self.path)
        reopened.review(attempt_id, 16, "回放确认")
        output = self.directory / "跳绳成绩.csv"
        reopened.export_csv(output, {"exercise": "jump_rope"})
        with output.open(encoding="utf-8-sig", newline="") as stream:
            (row,) = csv.DictReader(stream)
        self.assertEqual(row["项目"], "跳绳")
        self.assertEqual((row["机器次数"], row["人工确认次数"]), ("15", "16"))
        self.assertEqual(row["复核原因"], "一次跳跃出现多个过绳信号")
        self.assertEqual((row["录像路径"], row["录像状态"]), (video, "已保存"))
        self.assertEqual(reopened.get(previous["attempt_id"])["count"], 12)

    def test_failed_export_leaves_no_partial_file_and_database_remains_usable(self) -> None:
        attempt_id = self.records.create_attempt("situp")["attempt_id"]
        output = self.directory / "失败.csv"
        with patch("sport_vision.storage.client_records.csv.writer") as writer:
            writer.return_value.writerow.side_effect = [None, OSError("磁盘已满")]
            with self.assertRaisesRegex(OSError, "磁盘已满"):
                self.records.export_csv(output)
        self.assertFalse(output.exists())
        self.assertEqual(list(self.directory.glob("*.tmp")), [])
        self.records.checkpoint(
            attempt_id, count=2, elapsed=4, started=True, phase="running", review_reasons=[]
        )
        self.records.export_csv(output)
        self.assertTrue(output.exists())

    def test_slow_export_releases_read_snapshot_before_writing_file(self) -> None:
        attempt_id = self.records.create_attempt("situp")["attempt_id"]
        output = self.directory / "慢速导出.csv"
        entered, resume = Event(), Event()
        failures: list[Exception] = []
        actual_writer = csv.writer

        class SlowWriter:
            def __init__(self, stream):
                self.writer = actual_writer(stream)

            def writerow(self, row):
                entered.set()
                if not resume.wait(3):
                    raise RuntimeError("导出测试未恢复")
                self.writer.writerow(row)

        def export() -> None:
            try:
                self.records.export_csv(output)
            except Exception as error:
                failures.append(error)

        with patch("sport_vision.storage.client_records.csv.writer", side_effect=SlowWriter):
            thread = Thread(target=export)
            thread.start()
            try:
                self.assertTrue(entered.wait(3))
                self.records.checkpoint(
                    attempt_id,
                    count=7,
                    elapsed=10,
                    started=True,
                    phase="running",
                    review_reasons=[],
                )
            finally:
                resume.set()
                thread.join(timeout=3)
        self.assertFalse(thread.is_alive())
        self.assertEqual(failures, [])
        self.assertEqual(self.records.get(attempt_id)["count"], 7)
        with output.open(encoding="utf-8-sig", newline="") as stream:
            self.assertEqual(list(csv.DictReader(stream))[0]["机器次数"], "")

    def test_invalid_score_rejected_without_changing_record(self) -> None:
        attempt_id = self.records.create_attempt("situp")["attempt_id"]
        for count, elapsed in ((-1, 2), (True, 2), (1.2, 2), (1, -2), (1, float("inf"))):
            with self.subTest(count=count, elapsed=elapsed), self.assertRaises(ValueError):
                self.records.checkpoint(
                    attempt_id,
                    count=count,
                    elapsed=elapsed,
                    started=True,
                    phase="running",
                    review_reasons=[],
                )
        self.assertIsNone(self.records.get(attempt_id)["count"])
