"""四路真实状态机的共同时间、异常隔离和归档验证。"""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from sport_vision.application.quad_controller import QuadController
from sport_vision.storage.client_records import ClientRecords
from tests.helpers.quad import Bell, Clock, ManualStation
from tests.helpers.alert_voice import AlertVoice


class QuadTests(unittest.TestCase):
    def test_only_enabled_cameras_connect_and_nonadjacent_lanes_finish(self):
        self.group._command(
            "connect",
            dict(
                lanes=[
                    dict(source=0, device_key="a", station_id="1"),
                    dict(source=2, device_key="c", station_id="3"),
                ]
            ),
        )
        self.step()
        self.assertIsNone(self.group.stations[1]._feed)
        self.assertIsNone(self.group.stations[3]._feed)
        self.ready()
        self.step(60.1)
        self.assertEqual(self.group._phase, "finished")
        self.assertEqual({row["station_id"] for row in self.group._rows}, {"1", "3"})
        self.assertEqual(len(self.group._records.list_attempts()), 2)
        self.assertTrue(self.group._can_next())

    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.clock = Clock()
        self.events = []
        self.enterContext(patch("sport_vision.application.controller.draw_overlay"))
        self.group = QuadController(
            lambda *event: self.events.append(event),
            self.directory,
            station_factory=lambda callback, **kw: ManualStation(callback, clock=self.clock, **kw),
            clock=self.clock,
            bell_factory=Bell,
            start_thread=False,
        )
        self.group._initialize()
        self.addCleanup(lambda: [station._dispose() for station in self.group.stations])
        self.group._drain()
        self.group._command(
            "connect", dict(lanes=[dict(source=i, device_key=str(i)) for i in range(4)])
        )
        self.step()

    def step(self, seconds=0, *, missing=None, ups=()):
        self.clock.now += seconds
        for lane, station in enumerate(self.group.stations):
            station.frame(up=lane in ups, present=lane != missing)
        self.group._drain()
        self.group._tick()
        self.group._drain()

    def prepare(self, *, speech_enabled=False):
        self.group._command(
            "prepare",
            dict(
                students=[dict(student_id=f"学生{i}") for i in range(4)],
                recording_enabled=False,
                speech_enabled=speech_enabled,
            ),
        )
        self.group._drain()

    def ready(self):
        self.prepare()
        for _ in range(36):
            self.step(0.1)
        self.assertEqual(self.group._phase, "scheduled")
        self.group._publish(force=True)
        self.assertTrue(0 < self.events[-1][1]["remaining"] <= 5)
        start = self.group._start_at
        while self.clock.now < start:
            self.step(min(0.1, start - self.clock.now))
        self.assertEqual(self.group._phase, "running")
        return start

    def test_same_start_deadline_and_independent_scores_two_groups(self):
        start = self.ready()
        for _ in range(5):
            self.step(0.1, ups=(0, 2))
        self.step(0.1)
        self.assertEqual(
            [station._session_values()["count"] for station in self.group.stations], [1, 0, 1, 0]
        )
        for _ in range(595):
            self.step(0.1)
        self.step(0.01)
        self.assertEqual(self.group._phase, "finished")
        records = ClientRecords(self.directory / "records.sqlite3").list_attempts()
        self.assertEqual(len({row["started_at"] for row in records}), 1)
        self.assertEqual(len({row["group_id"] for row in records}), 1)
        self.assertEqual({row["station_id"] for row in records}, {"1", "2", "3", "4"})
        self.assertTrue(
            all(row["elapsed"] == 60 and row["end_reason"] == "completed" for row in records)
        )
        self.assertEqual(
            {station._session.deadline for station in self.group.stations}, {start + 60}
        )
        self.assertTrue(self.group._can_next())
        original_ids = {row["attempt_id"] for row in records}
        self.group._command("next", {})
        self.step(0.1)
        self.prepare()
        self.group._command("stop", {})
        self.step()
        all_rows = ClientRecords(self.directory / "records.sqlite3").list_attempts()
        self.assertEqual(len(all_rows), 8)
        self.assertTrue(
            all(row["count"] is None for row in all_rows if row["attempt_id"] not in original_ids)
        )

    def test_missing_athlete_does_not_delay_common_start_or_stop_saving(self):
        self.prepare()
        for _ in range(62):
            self.step(0.1, missing=3)
        self.assertEqual(self.group._phase, "running")
        self.assertTrue(
            all(station._session_values()["started"] for station in self.group.stations)
        )
        self.group._command("stop", {})
        self.step()
        self.assertTrue(
            all(row["count"] == 0 and row["started_at"] is not None for row in self.group._rows)
        )
        self.assertTrue(self.group._can_next())

    def test_departure_during_countdown_does_not_cancel_start(self):
        self.prepare()
        for _ in range(36):
            self.step(0.1)
        self.assertEqual(self.group._phase, "scheduled")
        start = self.group._start_at
        self.step(start - self.clock.now - 0.2, missing=2)
        self.step(0.2, missing=2)
        self.assertEqual(self.group._phase, "running")
        self.assertTrue(
            all(station._session.deadline == start + 60 for station in self.group.stations)
        )
        self.assertEqual(self.group._bell.plays, 0)

    def test_scheduled_person_readiness_expiry_does_not_cancel_countdown(self):
        self.prepare()
        for _ in range(36):
            self.step(0.1)
        self.clock.now = self.group._start_at - 0.2
        self.group._tick()
        self.group._drain()
        self.group._tick()
        self.assertEqual(self.group._phase, "scheduled")
        self.step(0.2)
        self.assertEqual(self.group._phase, "running")

    def test_prestart_rise_cannot_be_completed_into_a_test_repetition(self):
        self.prepare()
        for _ in range(36):
            self.step(0.1)
        self.step(self.group._start_at - self.clock.now - 0.4, ups=(0, 1, 2, 3))
        self.step(self.group._start_at - self.clock.now, ups=(0, 1, 2, 3))
        self.assertEqual(self.group._phase, "running")
        self.step(0.1)
        self.assertEqual(
            [station._session_values()["count"] for station in self.group.stations],
            [0, 0, 0, 0],
        )
        self.step(0.1, ups=(0, 1, 2, 3))
        self.step(0.2)
        self.assertEqual(
            [station._session_values()["count"] for station in self.group.stations],
            [1, 1, 1, 1],
        )

    def test_late_group_cancellation_clears_provisional_child_start_checkpoints(self):
        self.prepare()
        for _ in range(36):
            self.step(0.1)
        self.clock.now = self.group._start_at + 0.1
        # 子机位已跨过预置起点，但组调度仍缺少一路同步确认。
        for station in self.group.stations:
            station.frame()
        self.group._drain()
        before = self.group._records.list_attempts()
        self.assertTrue(all(row["started_at"] is not None for row in before))
        self.group.states[3]["scheduled_start"] = None
        self.group._tick()
        self.group._drain()
        self.step()
        self.assertEqual(self.group._phase, "finished")
        self.assertTrue(
            all(row["count"] is None and row["started_at"] is None for row in self.group._rows)
        )
        self.assertEqual(self.group._bell.plays, 0)

    def test_four_views_of_same_motion_keep_four_independent_scores(self):
        self.ready()
        for _ in range(3):
            self.step(0.1, ups=(0, 1, 2, 3))
        for _ in range(3):
            self.step(0.1)
        self.assertEqual(
            [station._session_values()["count"] for station in self.group.stations], [1, 1, 1, 1]
        )
        for _ in range(3):
            self.step(0.1, ups=(0, 1, 2, 3))
        for _ in range(3):
            self.step(0.1)
        self.assertEqual(
            [station._session_values()["count"] for station in self.group.stations], [2, 2, 2, 2]
        )
        self.group._command("stop", {})
        self.step()
        self.assertEqual([row["count"] for row in self.group._rows], [2, 2, 2, 2])

    def test_repeated_prepare_does_not_abort_active_group(self):
        self.ready()
        self.group.command("prepare", students=[{}] * 4)
        self.group._drain()
        self.assertEqual(self.group._phase, "running")
        self.assertTrue(all(station._active for station in self.group.stations))

    def start_with_voice(self):
        voice = AlertVoice()
        self.group._speaker_factory = lambda: voice
        self.prepare(speech_enabled=True)
        for _ in range(36):
            voice.busy = False
            self.step(0.1)
        start = self.group._start_at
        while self.clock.now < start:
            voice.busy = False
            self.step(min(0.1, start - self.clock.now))
        voice.busy = False
        return voice

    def test_countdown_and_start_are_shared_once_by_all_four_lanes(self):
        voice = self.start_with_voice()
        self.assertEqual(voice.spoken, ["预备", "5", "4", "3", "2", "1", "开始"])
        self.assertEqual(self.group._phase, "running")
        self.assertEqual(
            {station._session.deadline for station in self.group.stations},
            {self.group._start_at + 60},
        )

    def test_group_switch_keeps_models_and_speech_ready_while_results_play(self):
        from unittest.mock import Mock

        voice = self.start_with_voice()
        factory = Mock(return_value=voice)
        self.group._speaker_factory = factory
        workers = [station._worker for station in self.group.stations]
        self.step(60.1)
        self.assertTrue(voice.busy)
        self.assertTrue(self.group._can_next())
        self.group._command("next", {})
        self.group._drain()
        self.group._tick()
        self.assertTrue(self.group._can_prepare())
        self.assertTrue(voice.busy)
        self.prepare(speech_enabled=True)
        factory.assert_not_called()
        self.assertEqual([station._worker for station in self.group.stations], workers)
        self.assertEqual(voice.spoken[-1], "预备")

    def test_next_group_can_be_selected_during_bell_but_prompt_waits(self):
        voice = self.start_with_voice()
        self.group._bell.busy = True
        self.step(60.1)
        self.assertTrue(self.group._can_next())
        self.group._command("next", {})
        self.group._drain()
        self.group._tick()
        self.prepare(speech_enabled=True)
        previous = list(voice.spoken)
        self.step(0.1)
        self.assertEqual(voice.spoken, previous)
        self.assertIsNone(self.group._start_at)
        self.group._bell.busy = False
        self.step(0.1)
        self.assertEqual(voice.spoken[-1], "预备")

    def test_model_readiness_waits_before_the_five_second_countdown(self):
        voice = AlertVoice()
        self.group._speaker_factory = lambda: voice
        self.prepare(speech_enabled=True)
        voice.busy = False
        self.clock.now += 10
        self.group._tick()
        self.group._publish(force=True)
        self.assertEqual(voice.spoken, ["预备"])
        self.assertFalse(self.events[-1][1]["counting_down"])
        self.assertEqual(self.events[-1][1]["remaining"], 5)
        for _ in range(10):
            self.step(0.1)
            if self.group._start_at is not None:
                break
        self.group._publish(force=True)
        self.assertEqual(self.group._start_at, self.clock.now + 5)
        self.assertEqual(voice.spoken, ["预备", "5"])
        self.assertTrue(self.events[-1][1]["counting_down"])

    def test_stalled_countdown_cancels_before_shared_start_without_a_score(self):
        voice = AlertVoice()
        self.group._speaker_factory = lambda: voice
        self.prepare(speech_enabled=True)
        voice.busy = False
        for _ in range(36):
            self.step(0.1)
        start = self.group._start_at
        while self.clock.now < start - 0.05:
            self.step(min(0.1, start - 0.05 - self.clock.now))
        self.step()
        self.assertEqual(self.group._phase, "finished")
        self.assertNotIn("开始", voice.spoken)
        self.assertTrue(all(row["count"] is None for row in self.group._rows))
        self.assertTrue(all(row["started_at"] is None for row in self.group._rows))
        self.assertGreater(voice.stops, 0)
        reason = "倒数语音未能及时完成，本组未开测；请检查音频后重新准备"
        self.assertIn(reason, self.group._feedback)
        self.assertTrue(all(reason in row["review_reasons"] for row in self.group._rows))
        self.assertTrue(
            all(reason in row["review_reasons"] for row in self.group._records.list_attempts())
        )

    def test_stopping_countdown_discards_pending_digits_and_start(self):
        voice = AlertVoice()
        self.group._speaker_factory = lambda: voice
        self.prepare(speech_enabled=True)
        voice.busy = False
        for _ in range(36):
            self.step(0.1)
        self.step(1)
        self.assertTrue(self.group._cues.countdown_pending)
        self.group._command("stop", {})
        self.assertFalse(self.group._cues.preparation_pending)
        for _ in range(10):
            voice.busy = False
            self.step(1)
        self.assertNotIn("开始", voice.spoken)
        self.assertTrue(all(row["count"] is None for row in self.group._rows))
        self.assertEqual(self.group._phase, "finished")

    def set_warning(self, lane, *, message="未抱头", episode=1, captured=None):
        self.group.states[lane]["form_warning"] = dict(
            message=message,
            episode=episode,
            captured_at=self.clock.now if captured is None else captured,
        )

    def test_numbered_warning_plays_once_and_deadline_cancels_before_bell(self):
        voice = self.start_with_voice()
        self.set_warning(2)
        self.group._tick()
        self.assertEqual(voice.spoken[-1], "3号未抱头")
        self.group._tick()
        self.assertEqual(voice.spoken.count("3号未抱头"), 1)
        self.clock.now = self.group._start_at + 60
        self.group._tick()
        self.assertEqual(voice.stops, 1)
        self.assertEqual(self.group._bell.plays, 1)
        self.assertFalse(voice.busy)

    def test_stale_other_round_and_after_deadline_warnings_are_ignored(self):
        voice = self.start_with_voice()
        self.set_warning(0, captured=self.clock.now - 1)
        self.set_warning(1)
        self.group.states[1]["attempt"] = dict(attempt_id="上一轮")
        self.group._tick()
        self.assertEqual(voice.spoken, ["预备", "5", "4", "3", "2", "1", "开始"])
        self.clock.now = self.group._start_at + 60
        self.set_warning(2)
        self.group._tick()
        self.assertEqual(voice.spoken, ["预备", "5", "4", "3", "2", "1", "开始"])

    def test_missing_arm_ack_cancels_before_start(self):
        self.prepare()
        for _ in range(36):
            self.step(0.1)
        self.group.states[3]["scheduled_start"] = None
        self.clock.now = self.group._start_at - 0.2
        self.group._tick()
        self.group._drain()
        self.group._tick()
        self.assertEqual(self.group._phase, "finished")
        self.assertTrue(all(row["count"] is None for row in self.group._rows))

    def test_stale_equipment_observations_do_not_pass_barrier(self):
        self.prepare()
        self.clock.now += 1
        self.group._tick()
        self.assertEqual(self.group._phase, "prep")
        self.assertIsNone(self.group._start_at)

    def test_rejected_prepare_finishes_unclaimed_row_without_zero_score(self):
        self.group.stations[3].reject_prepare = True
        self.prepare()
        self.step()
        self.assertEqual(self.group._phase, "finished")
        self.assertTrue(self.group._can_next())
        self.assertTrue(all(row["count"] is None for row in self.group._rows))
        self.assertEqual(len(ClientRecords(self.directory / "records.sqlite3").list_attempts()), 4)

    def test_arm_rejection_cancels_all_before_common_start(self):
        self.group.stations[3].reject_arm = True
        self.prepare()
        for _ in range(36):
            self.step(0.1)
        self.step(0.1)
        self.assertEqual(self.group._phase, "finished")
        self.assertTrue(
            all(row["count"] is None and row["started_at"] is None for row in self.group._rows)
        )

    def test_one_camera_fault_preserves_score_other_three_finish(self):
        self.ready()
        for _ in range(5):
            self.step(0.1, ups=(0,))
        self.step(0.1)
        self.group.stations[0]._feed.error = "模拟断流"
        self.step(0.1)
        self.assertEqual(self.group.stations[0]._session_values()["count"], 1)
        self.assertTrue(self.group.stations[0]._active)
        self.assertIsNone(self.group.stations[0]._attempt["finished_at"])
        self.assertEqual(self.group._phase, "running")
        for _ in range(595):
            self.step(0.1)
        self.assertEqual(self.group._phase, "finished")
        records = self.group._rows
        self.assertEqual(records[0]["end_reason"], "completed")
        self.assertEqual(records[0]["elapsed"], 60)
        self.assertIn("模拟断流", records[0]["review_reasons"])
        self.assertTrue(all(row["end_reason"] == "completed" for row in records[1:]))

    def test_all_cameras_fail_but_group_and_lane_clocks_reach_shared_deadline(self):
        start = self.ready()
        for station in self.group.stations:
            station._feed.error = "模拟全部断流"
        self.step(start + 20 - self.clock.now)
        self.assertEqual(self.group._phase, "running")
        self.assertTrue(all(station._active for station in self.group.stations))
        self.assertTrue(
            all(station._session_values()["remaining"] == 40 for station in self.group.stations)
        )
        self.assertTrue(all(not row.get("finished_at") for row in self.group._rows))
        self.step(40)
        self.assertEqual(self.group._phase, "finished")
        self.assertEqual(self.group._bell.plays, 1)
        self.assertTrue(
            all(
                row["elapsed"] == 60 and row["end_reason"] == "completed"
                for row in self.group._rows
            )
        )
        self.assertTrue(all("模拟全部断流" in row["review_reasons"] for row in self.group._rows))

    def test_exited_station_does_not_stop_shared_clock_and_saves_at_deadline(self):
        start = self.ready()
        station = self.group.stations[0]
        station.close()
        with patch.object(station, "frame"):
            self.step(1)
            self.assertEqual(self.group._phase, "running")
            self.assertIsNone(self.group._rows[0]["finished_at"])
            self.step(start + 60 - self.clock.now)
        self.assertEqual(self.group._phase, "finished")
        self.assertEqual(self.group._rows[0]["elapsed"], 60)
        self.assertEqual(self.group._rows[0]["end_reason"], "completed")
        self.assertIn("机位意外退出", self.group._rows[0]["review_reasons"])
        self.assertEqual(len({row["started_at"] for row in self.group._rows}), 1)

    def test_camera_failure_during_countdown_keeps_scheduled_start_and_deadline(self):
        self.prepare()
        self.step(0.1)
        self.assertEqual(self.group._phase, "scheduled")
        start = self.group._start_at
        for station in self.group.stations:
            station._feed.error = "模拟倒数期间断流"
        self.step(start - self.clock.now)
        self.assertEqual(self.group._phase, "running")
        self.assertTrue(all(station._active for station in self.group.stations))
        self.assertEqual(
            {station._session.deadline for station in self.group.stations}, {start + 60}
        )
        self.step(60)
        self.assertEqual(self.group._phase, "finished")
        self.assertTrue(all(row["elapsed"] == 60 for row in self.group._rows))

    def test_save_failure_blocks_next_and_exit_until_retry(self):
        self.ready()
        records = self.group._records
        original = records.finish
        with patch.object(records, "finish", side_effect=OSError("模拟写盘失败")):
            self.group._command("stop", {})
            self.step()
            self.assertFalse(self.group._can_next())
            self.group._command("shutdown", {})
            self.group._tick()
            self.assertTrue(any(kind == "close_rejected" for kind, _ in self.events))
        self.assertIsNotNone(original)
        self.group._command("retry_save", {})
        self.step()
        self.assertTrue(self.group._can_next())
        self.group._command("shutdown", {})
        self.group._tick()
        self.group._drain()
        self.group._tick()
        self.assertTrue(self.group._closed)

    def test_group_query_export_and_review_keep_machine_count(self):
        self.ready()
        self.group._command("stop", {})
        self.step()
        store = self.group._records
        record = self.group._rows[0]
        store.review(record["attempt_id"], 2, "根据录像复核")
        queried = store.list_attempts(group_id=record["group_id"])
        self.assertEqual(len(queried), 4)
        self.assertEqual(store.get(record["attempt_id"])["count"], 0)
        path = self.directory / "组成绩.csv"
        store.export_csv(path, filters={"group_id": record["group_id"]})
        with path.open(encoding="utf-8-sig", newline="") as source:
            rows = list(csv.DictReader(source))
        self.assertEqual(len(rows), 4)
        self.assertTrue(all(row["组编号"] == record["group_id"] for row in rows))

    def test_ready_start_voice_and_deadline_bell_do_not_wait_for_saving(self):
        from types import SimpleNamespace

        spoken = []
        voice = SimpleNamespace(
            busy=False,
            play=lambda text: spoken.append((self.clock.now, text)),
            __exit__=lambda *args: None,
        )
        self.group._speaker_factory = lambda: voice
        self.prepare(speech_enabled=True)
        self.assertEqual([text for _, text in spoken], ["预备"])
        for _ in range(36):
            self.step(0.1)
        start = self.group._start_at
        while self.clock.now < start:
            self.step(min(0.1, start - self.clock.now))
        self.assertEqual(spoken[-1], (start, "开始"))
        self.assertEqual(
            {station._session.deadline for station in self.group.stations}, {start + 60}
        )
        self.clock.now = start + 60
        self.group._tick()
        self.assertEqual(self.group._bell.plays, 1)
        self.assertTrue(all(not row.get("finished_at") for row in self.group._rows))
        self.assertFalse(self.group._can_next())
        self.group._bell.busy = True
        self.step()
        self.assertEqual(self.group._phase, "finished")
        self.assertEqual(spoken[-1][1], "开始")
        self.group._bell.busy = False
        self.group._tick()
        self.assertIn("本组测试结束", spoken[-1][1])
        self.assertEqual(self.group._bell.plays, 1)

    def test_reset_preserves_round_and_recovers_without_erasing_history(self):
        self.ready()
        for _ in range(5):
            self.step(0.1, ups=(0, 2))
        self.step(0.1)
        ids = {row["attempt_id"] for row in self.group._rows}
        self.group._command("reset", {})
        for _ in range(3):
            self.step(0.1)
        self.assertEqual(self.group._phase, "idle")
        self.assertFalse(self.group._rows)
        self.assertEqual(self.group._bell.plays, 0)
        self.group._publish(force=True)
        self.assertEqual(self.events[-1][1]["remaining"], 60)
        self.assertTrue(
            all(station._session_values()["count"] is None for station in self.group.stations)
        )
        records = self.group._records.list_attempts()
        self.assertEqual({row["attempt_id"] for row in records}, ids)
        self.assertEqual(
            {row["station_id"]: row["count"] for row in records}, {"1": 1, "2": 0, "3": 1, "4": 0}
        )
        self.assertTrue(all("老师复位，本轮中断" in row["review_reasons"] for row in records))
        self.prepare()
        self.assertTrue(ids.isdisjoint({row["attempt_id"] for row in self.group._rows}))

    def test_reset_during_preparation_does_not_start_or_ring_later(self):
        self.prepare()
        self.step(0.1)
        self.group._command("reset", {})
        for _ in range(3):
            self.step(0.1)
        self.step(70)
        self.assertFalse(self.group._rows)
        self.assertEqual(self.group._bell.plays, 0)
        self.assertTrue(all(row["count"] is None for row in self.group._records.list_attempts()))

    def test_reset_waits_for_failed_save_and_finishes_after_retry(self):
        self.ready()
        with patch.object(self.group._records, "finish", side_effect=OSError("模拟写盘失败")):
            self.group._command("reset", {})
            self.step()
            self.assertTrue(self.group._reset_pending)
            self.assertTrue(self.group._rows)
            self.assertFalse(self.group._can_next())
        self.group._command("retry_save", {})
        for _ in range(3):
            self.step(0.1)
        self.assertFalse(self.group._rows)
        self.assertFalse(self.group._reset_pending)
        self.assertEqual(len(self.group._records.list_attempts()), 4)

    def test_late_athlete_uses_original_shared_deadline(self):
        self.prepare()
        for _ in range(62):
            self.step(0.1, missing=3)
        self.assertEqual(self.group._phase, "running")
        start = self.group._start_at
        for _ in range(8):
            self.step(0.1)
        self.assertEqual(self.group._phase, "running")
        for _ in range(5):
            self.step(0.1, ups=(3,))
        self.step(0.1)
        self.assertEqual(self.group.stations[3]._session_values()["count"], 1)
        self.assertEqual(self.group.stations[3]._session.deadline, start + 60)

    def test_each_station_requests_situp_candidates_and_bounded_input_size(self):
        for station in self.group.stations:
            self.assertTrue(station._worker.options["situp_candidates"])
            self.assertEqual(station._worker.options["_max_side"], 960)

    def test_failed_speech_cancels_preparation_instead_of_starting_silently(self):
        from types import SimpleNamespace

        self.group._speaker_factory = lambda: SimpleNamespace(
            busy=False, failed=True, play=lambda text: None, __exit__=lambda *args: None
        )
        self.prepare(speech_enabled=True)
        self.step(0.1)
        self.step(0.1)
        self.assertEqual(self.group._phase, "finished")
        self.assertTrue(all(row["count"] is None for row in self.group._rows))
        self.assertIsNone(self.group._start_at)


if __name__ == "__main__":
    unittest.main()
