"""班级名单解析、原子导入与分组进度的回归。"""

from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from sport_vision.storage.class_roster import ClassRoster, parse_roster
from sport_vision.storage.client_records import ClientRecords


class ClassRosterTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.directory / "records.sqlite3"
        self.roster = ClassRoster(self.path)
        self.records = ClientRecords(self.path)

    def members(self, total=5, class_name="一班"):
        return [
            {"class_name": class_name, "student_id": f"{i:03}", "student_name": f"学生{i}"}
            for i in range(total)
        ]

    def create_group(self, class_id, members=None):
        members = self.roster.next_students(class_id) if members is None else members
        return self.records.create_group(
            [dict(row, station_id=str(i + 1)) for i, row in enumerate(members)],
            class_id=class_id,
            recording_enabled=False,
        )

    def finish(self, attempt, **overrides):
        values = dict(
            count=20,
            elapsed=60,
            started=True,
            end_reason="completed",
            review_reasons=[],
            video_path=None,
            video_error="",
            recording_enabled=False,
        )
        values.update(overrides)
        return self.records.finish(attempt["attempt_id"], **values)

    def test_parse_excel_csv_preserves_leading_zeroes_and_both_chinese_encodings(self):
        path = self.directory / "一班.csv"
        for encoding in ("utf-8-sig", "gb18030"):
            path.write_text("班级,学号,姓名\n一班,0001,张三\n一班,0002,李四\n", encoding=encoding)
            students = parse_roster(path)
            self.assertEqual(students[0]["student_id"], "0001")
            self.assertEqual(students[1]["student_name"], "李四")
            self.assertEqual(students[0]["class_name"], "一班")

    def test_optional_class_uses_filename_or_explicit_name_and_quoted_names_work(self):
        path = self.directory / "初一一班.csv"
        path.write_text(' 学生编号 , 姓名 \n001,"张,三"\n,,\n', encoding="utf-8")
        # Extra fields are rejected even on an otherwise blank row.
        with self.assertRaisesRegex(ValueError, "列数"):
            parse_roster(path)
        path.write_text(' 学生编号 , 姓名 \n001,"张,三"\n\n', encoding="utf-8")
        self.assertEqual(parse_roster(path)[0]["class_name"], "初一一班")
        result = parse_roster(path, "二班")
        self.assertEqual(result[0]["class_name"], "二班")
        self.assertEqual(result[0]["student_name"], "张,三")

    def test_invalid_csv_rejected_without_silent_missing_fields(self):
        path = self.directory / "名单.csv"
        cases = (
            ("", "名单为空"),
            ("学号,名称\n001,张三\n", "姓名"),
            ("学号,姓名,姓名\n001,张三,李四\n", "表头重复"),
            ("学生编号,学号,姓名\n001,001,张三\n", "学生编号"),
            ("学号,姓名\n,张三\n", "学生编号不能为空"),
            ("学号,姓名\n001,\n", "姓名不能为空"),
            ("班级,学号,姓名\n,001,张三\n", "班级不能为空"),
            ("学号,姓名\n001,张三\n001,李四\n", "编号重复"),
            ('学号,姓名\n001,"张三\n', "格式错误"),
            ("学号,姓名\n001\n", "姓名不能为空"),
        )
        for content, expected in cases:
            with self.subTest(content=content):
                path.write_text(content, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, expected):
                    parse_roster(path)
        with self.assertRaisesRegex(ValueError, "CSV"):
            parse_roster(self.directory / "名单.xlsx")
        with self.assertRaisesRegex(ValueError, "无法读取"):
            parse_roster(self.directory / "不存在.csv")

    def test_import_multiple_classes_order_and_duplicate_ids_between_classes(self):
        classes = self.roster.import_students(self.members(5) + self.members(2, "二班"))
        self.assertEqual([row["class_name"] for row in classes], ["一班", "二班"])
        self.assertEqual([row["total"] for row in classes], [5, 2])
        members = classes[0]["students"]
        self.assertEqual([row["position"] for row in members], list(range(5)))
        self.assertEqual([row["student_id"] for row in members], [f"{i:03}" for i in range(5)])
        self.assertEqual(classes[0]["pending"], 5)
        self.assertEqual(classes[0]["completed"], 0)
        self.assertEqual(len(ClassRoster(self.path).list_classes()), 2)

    def test_import_is_all_or_nothing_and_never_replaces_existing_roster(self):
        original = self.roster.import_students(self.members())[0]
        for members in (
            self.members(2, "新班") + self.members(3),
            self.members(2, "新班") + [dict(self.members()[0], student_name="")],
            self.members(2, "新班") + self.members(1, "新班"),
        ):
            with self.assertRaises(ValueError):
                self.roster.import_students(members)
            self.assertEqual(
                [row["class_id"] for row in self.roster.list_classes()], [original["class_id"]]
            )
        with self.assertRaisesRegex(ValueError, "名单为空"):
            self.roster.import_students([])

    def test_five_students_run_as_four_then_one_without_anonymous_records(self):
        class_id = self.roster.import_students(self.members())[0]["class_id"]
        first = self.create_group(class_id)
        self.assertEqual(len(first), 4)
        self.assertEqual(len({row["group_id"] for row in first}), 1)
        self.assertEqual(self.roster.get_class(class_id)["testing"], 4)
        with self.assertRaisesRegex(ValueError, "未结束"):
            self.roster.next_students(class_id)
        for row in first:
            self.finish(row)
        next_group = ClassRoster(self.path).next_students(class_id)
        self.assertEqual([row["student_id"] for row in next_group], ["004"])
        second = self.create_group(class_id, next_group)
        self.assertEqual(len(second), 1)
        self.assertNotEqual(second[0]["group_id"], first[0]["group_id"])
        self.finish(second[0], count=0)
        progress = self.roster.get_class(class_id)
        self.assertEqual((progress["total"], progress["completed"], progress["pending"]), (5, 5, 0))
        self.assertEqual(self.roster.next_students(class_id), [])
        self.assertEqual(len(self.records.list_attempts(class_id=class_id)), 5)
        self.assertFalse(
            any(row["student_id"].startswith("匿名") for row in self.records.list_attempts())
        )

    def test_retake_after_pending_students_preserves_original_and_links_new_attempt(self):
        class_id = self.roster.import_students(self.members())[0]["class_id"]
        first = self.create_group(class_id)
        for row in first:
            self.finish(row)
        self.records.review(first[1]["attempt_id"], 20, "需要重新测试", "retake")
        self.assertEqual(self.roster.get_class(class_id)["retake"], 1)
        pending = self.roster.next_students(class_id)
        self.assertEqual([row["student_id"] for row in pending], ["004", "001"])
        second = self.create_group(class_id, pending)
        self.assertEqual(second[1]["retry_of"], first[1]["attempt_id"])
        self.assertEqual(second[0]["retry_of"], None)
        for row in second:
            self.finish(row, count=22)
        self.assertEqual(self.records.get(first[1]["attempt_id"])["count"], 20)
        self.assertEqual(self.roster.get_class(class_id)["completed"], 5)

    def test_interrupted_and_unstarted_stay_in_retake_queue_after_reopen(self):
        class_id = self.roster.import_students(self.members(3))[0]["class_id"]
        first = self.create_group(class_id)
        self.finish(first[0], started=False, count=None, end_reason="cancelled")
        self.finish(first[1], elapsed=20, end_reason="equipment_interrupted")
        self.records.mark_interrupted()
        reopened = ClassRoster(self.path)
        progress = reopened.get_class(class_id)
        self.assertEqual(
            (progress["completed"], progress["retake"], progress["testing"]), (0, 3, 0)
        )
        self.assertEqual(len(reopened.next_students(class_id)), 3)

    def test_class_group_uses_roster_names_and_rejects_unknown_or_duplicate_students_atomically(
        self,
    ):
        class_id = self.roster.import_students(self.members())[0]["class_id"]
        rows = [dict(row, station_id=str(i + 1)) for i, row in enumerate(self.members(2))]
        for invalid in (
            [rows[0], dict(rows[1], student_id="未知")],
            [rows[0], dict(rows[1], student_id=rows[0]["student_id"])],
            [dict(rows[0], student_id="")],
            [dict(rows[0], station_id="5")],
            [rows[0], dict(rows[1], station_id="1")],
            [],
        ):
            with self.assertRaises(ValueError):
                self.records.create_group(invalid, class_id=class_id)
            self.assertEqual(self.records.list_attempts(), [])
        result = self.records.create_group(
            [dict(rows[0], student_name="错误姓名")], class_id=class_id
        )
        self.assertEqual(result[0]["student_name"], "学生0")
        self.assertEqual(result[0]["class_name"], "一班")
        with self.assertRaisesRegex(ValueError, "正在测试或已完成"):
            self.records.create_group([rows[0]], class_id=class_id)
        self.finish(result[0])
        with self.assertRaisesRegex(ValueError, "正在测试或已完成"):
            self.records.create_group([rows[0]], class_id=class_id)
        self.assertEqual(len(self.records.list_attempts()), 1)

    def test_concurrent_group_preparation_cannot_allocate_the_same_student_twice(self):
        class_id = self.roster.import_students(self.members(1))[0]["class_id"]
        selected = [dict(self.members(1)[0], station_id="1")]

        def allocate():
            try:
                return self.records.create_group(selected, class_id=class_id)
            except ValueError:
                return None

        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(lambda _: allocate(), range(2)))
        self.assertEqual(sum(row is not None for row in results), 1)
        self.assertEqual(len(self.records.list_attempts()), 1)

    def test_identical_id_in_other_class_or_manual_attempt_does_not_change_progress(self):
        classes = self.roster.import_students(self.members(1) + self.members(1, "二班"))
        first = self.create_group(classes[0]["class_id"])[0]
        self.finish(first)
        manual = self.records.create_attempt("situp", "000", "学生0")
        self.finish(manual)
        self.assertEqual(self.roster.get_class(classes[1]["class_id"])["waiting"], 1)
        self.assertEqual(self.roster.get_class(classes[0]["class_id"])["completed"], 1)

    def test_history_retake_keeps_class_association(self):
        class_id = self.roster.import_students(self.members(1))[0]["class_id"]
        original = self.create_group(class_id)[0]
        self.finish(original)
        retry = self.records.create_attempt(
            "situp", "000", "学生0", retry_of=original["attempt_id"]
        )
        self.assertEqual(retry["class_id"], class_id)
        self.assertEqual(self.roster.get_class(class_id)["testing"], 1)
        with self.assertRaisesRegex(ValueError, "正在测试"):
            self.records.create_attempt("situp", "000", "学生0", retry_of=original["attempt_id"])
        self.finish(retry)
        self.assertEqual(self.roster.get_class(class_id)["completed"], 1)

    def test_jump_rope_progress_and_retake_are_independent_of_other_exercises(self):
        class_id = self.roster.import_students(self.members(1))[0]["class_id"]
        self.finish(self.create_group(class_id)[0])
        self.assertEqual(self.roster.next_students(class_id, "jump_rope")[0]["student_id"], "000")
        original = self.records.create_attempt("jump_rope", "000", class_id=class_id)
        self.assertEqual(self.roster.get_class(class_id, "jump_rope")["testing"], 1)
        self.finish(original, count=75)
        self.assertEqual(self.roster.get_class(class_id, "jump_rope")["completed"], 1)
        self.roster.request_retake(original["attempt_id"])
        self.assertEqual(self.roster.get_class(class_id, "jump_rope")["retake"], 1)
        retry = self.records.create_attempt("jump_rope", "000", class_id=class_id)
        self.assertEqual(retry["retry_of"], original["attempt_id"])
        self.assertEqual(self.roster.get_class(class_id, "situp")["completed"], 1)

    def test_teacher_confirmed_interrupted_score_completes_class_but_unstarted_never_does(self):
        class_id = self.roster.import_students(self.members(2))[0]["class_id"]
        rows = self.create_group(class_id)
        self.finish(rows[0], elapsed=30, end_reason="equipment_interrupted")
        self.finish(rows[1], count=None, started=False, end_reason="early_stop")
        self.assertEqual(self.roster.get_class(class_id)["retake"], 2)
        self.records.review(rows[0]["attempt_id"], 20, "回看确认成绩有效")
        snapshot = self.roster.get_class(class_id)
        self.assertEqual(
            (snapshot["completed"], snapshot["confirmed"], snapshot["retake"]), (1, 1, 1)
        )
        self.assertEqual(
            [row["student_id"] for row in self.roster.next_students(class_id)], ["001"]
        )
        # Even a confirmation without a score cannot turn an unstarted test into completion.
        self.records.review(rows[1]["attempt_id"], None, "尚未开测")
        self.assertEqual(self.roster.get_class(class_id)["retake"], 1)
        self.records.review(rows[0]["attempt_id"], 20, "需要重测", "retake")
        self.assertEqual(self.roster.get_class(class_id)["retake"], 2)

    def test_request_retake_from_old_record_marks_latest_without_changing_old_reviews(self):
        class_id = self.roster.import_students(self.members(1))[0]["class_id"]
        original = self.create_group(class_id)[0]
        self.finish(original)
        self.records.review(original["attempt_id"], 20, "首次记录复核", "retake")
        latest = self.create_group(class_id)[0]
        self.finish(latest, count=25)
        self.records.review(latest["attempt_id"], 26, "人工补计一次")
        original_before = self.records.get(original["attempt_id"])
        result = self.roster.request_retake(original["attempt_id"])
        self.assertEqual(result["attempt_id"], latest["attempt_id"])
        self.assertEqual((result["count"], result["confirmed_count"]), (25, 26))
        self.assertEqual(result["class_id"], class_id)
        self.assertEqual(result["review_status"], "retake")
        self.assertEqual(result["history"][-1]["note"], "老师从测试记录安排重测")
        self.assertEqual(len(result["history"]), 2)
        self.assertEqual(self.records.get(original["attempt_id"]), original_before)
        self.assertEqual(self.roster.next_students(class_id)[0]["student_id"], "000")
        retried = self.create_group(class_id)[0]
        self.assertEqual(retried["retry_of"], latest["attempt_id"])

    def test_request_retake_rejects_latest_active_test_without_appending_review(self):
        class_id = self.roster.import_students(self.members(1))[0]["class_id"]
        original = self.create_group(class_id)[0]
        self.finish(original, end_reason="equipment_interrupted")
        latest = self.create_group(class_id)[0]
        with self.assertRaisesRegex(ValueError, "正在测试"):
            self.roster.request_retake(original["attempt_id"])
        self.assertEqual(self.records.get(original["attempt_id"])["history"], [])
        self.assertEqual(self.records.get(latest["attempt_id"])["history"], [])
        manual = self.records.create_attempt("situp", "手动编号")
        self.finish(manual)
        with self.assertRaisesRegex(ValueError, "不属于班级"):
            self.roster.request_retake(manual["attempt_id"])

    def test_result_csv_appends_class_column_and_supports_class_filter(self):
        class_id = self.roster.import_students(self.members(1))[0]["class_id"]
        original = self.create_group(class_id)[0]
        self.finish(original)
        self.records.create_attempt("pullup", "其它")
        output = self.directory / "成绩.csv"
        self.records.export_csv(output, {"class_id": class_id})
        with output.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            rows = list(reader)
        self.assertEqual(reader.fieldnames[-1], "班级")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["班级"], "一班")
        self.assertEqual(rows[0]["学生编号"], "000")

    def test_unknown_class_rejected(self):
        with self.assertRaisesRegex(ValueError, "未找到"):
            self.roster.get_class("missing")

    def test_additive_migration_retains_old_records(self):
        attempt = self.records.create_attempt("situp", "旧编号")
        # Simulate the database before roster support, preserving real records.
        with self.records._connection(write=True) as connection:
            connection.execute("DROP INDEX client_attempts_class_student")
            connection.execute("ALTER TABLE client_attempts DROP COLUMN class_id")
            connection.execute("DROP TABLE client_class_students")
            connection.execute("DROP TABLE client_classes")
        reopened = ClassRoster(self.path)
        self.assertEqual(reopened.records.get(attempt["attempt_id"])["student_id"], "旧编号")
        self.assertIsNone(reopened.records.get(attempt["attempt_id"])["class_id"])
        self.assertEqual(reopened.list_classes(), [])

    def test_concurrent_migration_of_old_database_preserves_rows_and_adds_columns_once(self):
        attempt = self.records.create_attempt("situp", "旧编号")
        with self.records._connection(write=True) as connection:
            connection.execute("DROP INDEX client_attempts_class_student")
            connection.execute("ALTER TABLE client_attempts DROP COLUMN class_id")
            connection.execute("DROP TABLE client_class_students")
            connection.execute("DROP TABLE client_classes")
        with ThreadPoolExecutor(max_workers=6) as executor:
            repositories = list(executor.map(lambda _: ClassRoster(self.path), range(6)))
        for repository in repositories:
            record = repository.records.get(attempt["attempt_id"])
            self.assertEqual(record["student_id"], "旧编号")
            self.assertIsNone(record["class_id"])
        self.assertEqual(len(self.roster.import_students(self.members(2))), 1)

    def test_concurrent_same_class_import_creates_exactly_one_roster(self):
        def import_one(_):
            try:
                return ClassRoster(self.path).import_students(self.members(5))
            except ValueError:
                return None

        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(import_one, range(2)))
        self.assertEqual(sum(result is not None for result in results), 1)
        classes = self.roster.list_classes()
        self.assertEqual(len(classes), 1)
        self.assertEqual(classes[0]["total"], 5)


if __name__ == "__main__":
    unittest.main()
