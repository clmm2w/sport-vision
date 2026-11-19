"""Exercise queued ID keys and immediate stop through the actual GUI poll."""

from contextlib import closing, nullcontext
import sqlite3
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from sport_vision.vision.pose_worker import InferenceCancelled
from tests.helpers.gym_scenario import ready_steps, StationScenario, Step
from tests.helpers.gym import pose


class LiveKeyOrderingTests(unittest.TestCase):
    def burst_scenario(self, keys, burst_length):
        steps = [Step(10 + index / 10, 10 + index / 10, key=key) for index, key in enumerate(keys)]
        scenario = StationScenario(self, steps)
        calls = []
        cancellations = []

        def install(stack, state):
            def infer(frame, timestamp_ms, poll):
                calls.append(state.index)
                if len(calls) == 1:
                    try:
                        for _ in range(burst_length):
                            poll()
                    except InferenceCancelled as error:
                        cancellations.append(error.key)
                        raise
                return [pose()]

            stack.enter_context(
                patch(
                    "sport_vision.cli.gym_station.PoseWorker",
                    return_value=nullcontext(SimpleNamespace(infer=infer)),
                )
            )

        run = scenario.run(install, automatic=False)
        return run, cancellations

    def test_id_request_then_q001_and_enter_stays_input_until_escape_exit(self):
        # The model consumes I and the entire ID before run_station can
        # dispatch the first key. Q must remain an ID character in that queue.
        run, cancellations = self.burst_scenario(
            [ord("i"), ord("Q"), ord("0"), ord("0"), ord("1"), 13, 27],
            6,
        )
        self.assertEqual(cancellations, [])
        self.assertEqual(run.attempts[-1].student, "Q001")
        self.assertEqual(run.scenario.index, 7)
        run.starts.assert_not_called()
        self.assertTrue(any("学生编号：Q001_" in lines for lines in run.overlays))

    def test_id_request_then_escape_cancels_input_before_q_quits_station(self):
        run, cancellations = self.burst_scenario([ord("I"), 27, ord("q")], 2)
        self.assertEqual(cancellations, [])
        self.assertEqual(run.scenario.index, 3)
        self.assertEqual(run.attempts[-1].student, "")
        run.starts.assert_not_called()
        self.assertTrue(any("学生编号：_" in lines for lines in run.overlays))

    def test_running_q_immediately_cancels_worker_and_preserves_confirmed_score(self):
        steps = ready_steps() + [Step(15.4, 15.4, key=ord("q")), Step(15.5, 15.5, key=ord("q"))]
        cancel_index = len(steps) - 2
        scenario = StationScenario(self, steps)
        calls = []
        cancellations = []

        def install(stack, state):
            def infer(frame, timestamp_ms, poll):
                calls.append(state.index)
                if state.index == cancel_index:
                    try:
                        poll()
                    except InferenceCancelled as error:
                        cancellations.append(error.key)
                        raise
                    self.fail("Q did not cancel the model call immediately")
                return state.current.poses if state.current.poses is not None else [pose()]

            stack.enter_context(
                patch(
                    "sport_vision.cli.gym_station.PoseWorker",
                    return_value=nullcontext(SimpleNamespace(infer=infer)),
                )
            )

        run = scenario.run(install)
        self.assertEqual(cancellations, [ord("q")])
        self.assertNotIn(len(steps) - 1, calls)
        self.assertEqual(run.attempts[-1].count, 1)
        self.assertEqual(run.attempts[-1].status, "early_stop")
        with closing(sqlite3.connect(run.records.path)) as connection:
            rows = connection.execute("SELECT count, status FROM attempts").fetchall()
        self.assertEqual(rows, [(1, "early_stop")])


if __name__ == "__main__":
    unittest.main()
