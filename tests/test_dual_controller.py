"""使用真实状态机验证 1、3 号机位的两人同步与独立归档。"""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from sport_vision.application.quad_controller import QuadController
from tests.helpers.alert_voice import AlertVoice, TimedVoice
from tests.helpers.quad import Bell, Clock, ManualStation


class DualControllerTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.clock = Clock()
        self.events = []
        self.voice = AlertVoice()
        self.enterContext(patch("sport_vision.application.controller.draw_overlay"))
        self.group = QuadController(
            lambda *event: self.events.append(event),
            self.directory,
            station_factory=lambda callback, **kw: ManualStation(callback, clock=self.clock, **kw),
            clock=self.clock,
            speaker_factory=lambda: self.voice,
            bell_factory=Bell,
            enabled_lanes=(0, 2),
            start_thread=False,
        )
        self.group._initialize()
        self.addCleanup(lambda: [station._dispose() for station in self.group.stations])
        self.addCleanup(self.group._close_speaker)
        self.group._drain()

    def connect(self):
        self.group._command(
            "connect",
            dict(
                lanes=[
                    dict(source=lane, device_key=str(lane), station_id=str(lane + 1))
                    for lane in self.group._enabled_lanes
                ]
            ),
        )
        self.step()

    def step(self, seconds=0, *, ups=(), missing=()):
        self.clock.now += seconds
        self.voice.busy = False
        for lane, station in enumerate(self.group.stations):
            station.frame(up=lane in ups, present=lane not in missing)
        self.group._drain()
        self.group._tick()
        self.group._drain()

    def state(self):
        self.group._publish(force=True)
        return next(value for kind, value in reversed(self.events) if kind == "state")

    def prepare(self, *, speech_enabled=False, students=None):
        self.group._command(
            "prepare",
            dict(
                students=students
                if students is not None
                else [dict(student_id="001", student_name="同学一"), dict(student_id="003")],
                speech_enabled=speech_enabled,
                recording_enabled=False,
            ),
        )
        self.group._drain()

    def start(self):
        self.prepare()
        for _ in range(36):
            self.step(0.1)
        self.assertEqual(self.group._phase, "scheduled")
        while self.clock.now < self.group._start_at:
            self.step(min(0.1, self.group._start_at - self.clock.now))
        self.assertEqual(self.group._phase, "running")
        return self.group._start_at

    def import_class(self):
        path = self.directory / "三人名单.csv"
        path.write_text("学生编号,姓名\n001,同学一\n002,同学二\n003,同学三\n", encoding="utf-8-sig")
        self.group._command("import_roster", dict(path=str(path), class_name="测试班"))

    def test_mode_starts_with_only_first_and_third_lane_enabled(self):
        self.import_class()
        state = self.state()
        self.assertEqual([row["enabled"] for row in state["lanes"]], [True, False, True, False])
        self.assertEqual(
            [(row["student_id"], row["station_id"]) for row in state["assigned_students"]],
            [("001", "1"), ("002", "3")],
        )
        self.connect()
        self.assertEqual(
            [station._feed is not None for station in self.group.stations],
            [True, False, True, False],
        )
        self.assertTrue(self.state()["can_prepare"])

    def test_connect_cannot_enable_other_modes_camera(self):
        with self.assertRaisesRegex(ValueError, "本模式"):
            self.group._command(
                "connect",
                dict(lanes=[dict(source=1, device_key="1", station_id="2")]),
            )
        self.assertEqual(self.group._enabled_lanes, [0, 2])
        self.assertTrue(all(station._feed is None for station in self.group.stations))

    def test_idle_mode_can_switch_to_second_and_fourth_camera_and_reassign_class(self):
        self.import_class()
        self.group._command("configure_lanes", dict(enabled_lanes=(1, 3)))
        state = self.state()
        self.assertEqual(state["configured_lanes"], [1, 3])
        self.assertEqual([row["enabled"] for row in state["lanes"]], [False, True, False, True])
        self.assertEqual(
            [(row["student_id"], row["station_id"]) for row in state["assigned_students"]],
            [("001", "2"), ("002", "4")],
        )
        self.connect()
        self.assertEqual(
            [station._feed is not None for station in self.group.stations],
            [False, True, False, True],
        )
        self.start()
        self.group._command("stop", {})
        self.step()
        self.assertEqual({row["station_id"] for row in self.group._rows}, {"2", "4"})
        self.assertIsNone(self.group.stations[0]._attempt)
        self.assertIsNone(self.group.stations[2]._attempt)

    def test_camera_selection_is_locked_while_connected_or_testing(self):
        self.connect()
        with self.assertRaisesRegex(ValueError, "断开摄像头"):
            self.group._command("configure_lanes", dict(enabled_lanes=(1, 3)))
        self.assertEqual(self.group._configured_lanes, (0, 2))
        self.prepare()
        with self.assertRaisesRegex(ValueError, "保存并处理本组"):
            self.group._command("configure_lanes", dict(enabled_lanes=(1, 3)))
        self.assertEqual(self.group._configured_lanes, (0, 2))
        self.assertEqual({row["station_id"] for row in self.group._rows}, {"1", "3"})

    def test_camera_selection_requires_two_distinct_valid_lanes(self):
        for lanes in ((1,), (1, 1), (1, 4), (-1, 3), (True, 3)):
            with self.subTest(lanes=lanes), self.assertRaises(ValueError):
                self.group._command("configure_lanes", dict(enabled_lanes=lanes))
            self.assertEqual(self.group._configured_lanes, (0, 2))

    def test_same_start_and_stop_keep_two_independent_scores(self):
        self.connect()
        start = self.start()
        for _ in range(5):
            self.step(0.1, ups=(0,))
        self.step(0.1)
        self.group._command("stop", {})
        self.step()
        self.assertEqual(self.group._phase, "finished")
        records = self.group._records.list_attempts()
        self.assertEqual(len(records), 2)
        self.assertEqual({row["station_id"]: row["count"] for row in records}, {"1": 1, "3": 0})
        self.assertEqual(
            {row["station_id"]: row["student_id"] for row in records}, {"1": "001", "3": "003"}
        )
        self.assertEqual(len({row["group_id"] for row in records}), 1)
        self.assertEqual(len({row["started_at"] for row in records}), 1)
        self.assertTrue(all(row["started_at"] and row["finished_at"] for row in records))
        self.assertAlmostEqual(records[0]["elapsed"], 0.6)
        self.assertAlmostEqual(records[1]["elapsed"], 0.6)
        self.assertEqual(
            {self.group.stations[lane]._session.deadline for lane in (0, 2)}, {start + 60}
        )
        self.assertTrue(self.group._can_next())
        self.assertIsNone(self.group.stations[1]._attempt)
        self.assertIsNone(self.group.stations[3]._attempt)

    def test_both_cameras_fail_and_manual_stop_uses_original_elapsed(self):
        self.connect()
        start = self.start()
        for lane in (0, 2):
            self.group.stations[lane]._feed.error = "模拟断流"
        self.step(10)
        self.assertEqual(self.group._phase, "running")
        self.assertEqual(self.state()["remaining"], 50)
        self.assertTrue(all(self.group.stations[lane]._active for lane in (0, 2)))
        self.group._command("stop", {})
        self.step()
        self.assertEqual(self.group._phase, "finished")
        self.assertTrue(
            all(
                row["end_reason"] == "early_stop" and row["elapsed"] == 10
                for row in self.group._rows
            )
        )
        self.assertEqual(
            {self.group.stations[lane]._session.deadline for lane in (0, 2)}, {start + 60}
        )

    def test_four_input_fields_keep_original_first_and_third_student(self):
        self.connect()
        self.prepare(students=[dict(student_id=f"学生{lane + 1}") for lane in range(4)])
        self.assertEqual(
            [(row["station_id"], row["student_id"]) for row in self.group._rows],
            [("1", "学生1"), ("3", "学生3")],
        )
        self.group._command("stop", {})
        self.step()
        self.assertEqual(self.group._phase, "finished")
        self.assertTrue(
            all(row["count"] is None and not row["started_at"] for row in self.group._rows)
        )
        self.assertTrue(self.group._can_next())

    def test_three_students_finish_in_two_and_one_with_original_station_numbers(self):
        self.import_class()
        self.connect()
        self.start()
        self.step(60.1)
        self.assertEqual(self.state()["class_roster"]["completed"], 2)
        self.group._command("next", {})
        self.step()
        state = self.state()
        self.assertEqual(
            [(row["student_id"], row["station_id"]) for row in state["assigned_students"]],
            [("003", "1")],
        )
        self.assertEqual([row["active"] for row in state["lanes"]], [True, False, False, False])
        self.start()
        self.assertIsNone(self.group.stations[2]._attempt)
        self.step(60.1)
        self.group._command("next", {})
        self.step()
        state = self.state()
        self.assertEqual(state["class_roster"]["completed"], 3)
        self.assertFalse(state["can_prepare"])
        self.assertEqual(state["assigned_students"], [])
        records = self.group._records.list_attempts()
        self.assertEqual(len(records), 3)
        self.assertEqual({row["student_id"] for row in records}, {"001", "002", "003"})
        self.assertEqual(len({row["group_id"] for row in records}), 2)

    def test_countdown_and_start_are_shared_by_both_lanes(self):
        self.connect()
        self.prepare(speech_enabled=True)
        for _ in range(100):
            self.step(0.1)
            if self.group._phase == "running":
                break
        self.assertEqual(self.group._phase, "running")
        self.assertEqual(self.voice.spoken, ["预备", "5", "4", "3", "2", "1", "开始"])
        self.assertEqual(
            self.group.stations[0]._group_start_at, self.group.stations[2]._group_start_at
        )

    def test_windows_countdown_finishes_before_start_and_keeps_full_scoring_window(self):
        self.connect()
        voice = TimedVoice(self.clock)
        self.group._speaker_factory = lambda: voice
        self.prepare(speech_enabled=True)
        for _ in range(160):
            self.clock.now += 0.05
            for station in self.group.stations:
                station.frame(present=False)
            self.group._drain()
            self.group._tick()
            self.group._drain()
            if self.group._phase == "running":
                break
        self.assertEqual(self.group._phase, "running")
        self.assertEqual(voice.spoken, ["预备", "5", "4", "3", "2", "1", "开始"])
        self.assertEqual(voice.countdown, ["5", "4", "3", "2", "1"])
        start = self.group._start_at
        self.assertEqual(
            {self.group.stations[lane]._session.deadline for lane in (0, 2)}, {start + 60}
        )
        self.clock.now = start + 60.1
        for station in self.group.stations:
            station.frame(present=False)
        self.group._drain()
        self.group._tick()
        self.assertEqual(self.group._phase, "finished")
        self.assertTrue(all(row["elapsed"] == 60 for row in self.group._rows))
        self.assertTrue(all(row["end_reason"] == "completed" for row in self.group._rows))

    def test_one_or_both_absent_athletes_still_hear_countdown_and_start(self):
        self.connect()
        for missing in ((2,), (0, 2)):
            with self.subTest(missing=missing):
                self.voice.spoken.clear()
                self.prepare(speech_enabled=True)
                for _ in range(70):
                    self.step(0.1, missing=missing)
                    if self.group._phase == "running":
                        break
                self.assertEqual(self.group._phase, "running")
                self.assertEqual(self.voice.spoken, ["预备", "5", "4", "3", "2", "1", "开始"])
                start = self.group._start_at
                self.assertLessEqual(start - self.group._prep_at, 5.2)
                self.assertEqual(
                    {self.group.stations[lane]._session.deadline for lane in (0, 2)}, {start + 60}
                )
                self.group._command("stop", {})
                for _ in range(3):
                    self.step(0.1, missing=missing)
                self.assertTrue(all(row["count"] == 0 for row in self.group._rows))
                self.assertTrue(self.group._can_next())
                self.group._command("next", {})
                self.step()

    def test_invalid_initial_lanes_are_rejected_before_background_work(self):
        for lanes in ((), (0, 0), (-1, 2), (0, 4), (False, 2)):
            with self.subTest(lanes=lanes), self.assertRaises(ValueError):
                QuadController(lambda *_: None, self.directory, enabled_lanes=lanes)


if __name__ == "__main__":
    unittest.main()
