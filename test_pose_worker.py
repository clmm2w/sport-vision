"""Spawn real child processes to verify bounded model failure and cancellation."""

import multiprocessing
import os
from pathlib import Path
import signal
from tempfile import TemporaryDirectory
from time import monotonic, sleep
import unittest
from unittest.mock import patch

import numpy as np

from pose_worker import InferenceCancelled, PoseWorker, PoseWorkerError


def echo_target(connection, model, num_poses):
    connection.send(("ready", None))
    while True:
        _, request_id, frame, timestamp_ms = connection.recv()
        connection.send(("result", request_id, [int(frame.sum()), timestamp_ms, num_poses]))


def stuck_initialization(connection, model, num_poses):
    sleep(60)


def stuck_inference(connection, model, num_poses):
    connection.send(("ready", None))
    connection.recv()
    sleep(60)


def stuck_before_receiving_frame(connection, model, num_poses):
    connection.send(("ready", None))
    sleep(60)


def crash_initialization(connection, model, num_poses):
    os._exit(17)


def crash_inference(connection, model, num_poses):
    connection.send(("ready", None))
    connection.recv()
    os._exit(19)


def error_target(connection, model, num_poses):
    connection.send(("error", "RuntimeError: model file is invalid"))


def inference_error_target(connection, model, num_poses):
    connection.send(("ready", None))
    connection.recv()
    connection.send(("error", "ValueError: camera frame is invalid"))


def wrong_request_target(connection, model, num_poses):
    connection.send(("ready", None))
    _, request_id, _, _ = connection.recv()
    connection.send(("result", request_id + 1, []))


def slow_start_target(connection, model, num_poses):
    sleep(0.25)
    echo_target(connection, model, num_poses)


def retry_target(connection, model, num_poses):
    marker = Path(model)
    if not marker.exists():
        marker.touch()
        connection.send(("ready", None))
        connection.recv()
        sleep(60)
    else:
        echo_target(connection, model, num_poses)


def ignores_terminate_target(connection, model, num_poses):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    connection.send(("ready", None))
    connection.recv()
    sleep(60)


class UserStopped(Exception):
    pass


class PoseWorkerTests(unittest.TestCase):
    def worker(self, target, **kwargs):
        return PoseWorker("fake-model", _target=target, _ready_timeout=2,
                          _infer_timeout=0.15, **kwargs)

    def assert_stopped(self, worker):
        self.assertIsNone(worker._process)
        self.assertIsNone(worker._connection)
        self.assertIsNone(worker._sender)

    def test_normal_results_reuse_one_process_and_preserve_request_timestamps(self):
        with self.worker(echo_target) as worker:
            self.assertEqual(worker.infer(np.ones((2, 3), dtype=np.uint8), 80), [6, 80, 4])
            process = worker._process
            self.assertEqual(worker.infer(np.zeros((2, 3), dtype=np.uint8), 160), [0, 160, 4])
            self.assertIs(worker._process, process)
            self.assertTrue(process.is_alive())
        self.assert_stopped(worker)

    def test_initialization_timeout_stops_process_and_keeps_polling(self):
        polls = []
        worker = PoseWorker("fake-model", _target=stuck_initialization,
                            _ready_timeout=0.15, _infer_timeout=0.15)
        started = monotonic()
        with worker, self.assertRaisesRegex(PoseWorkerError, "initialization timed out"):
            worker.infer(np.zeros((2, 3)), 1, poll=lambda: polls.append(monotonic()))
        self.assertLess(monotonic() - started, 2)
        self.assertGreaterEqual(len(polls), 3)
        self.assert_stopped(worker)

    def test_inference_timeout_stops_process_and_keeps_polling(self):
        polls = []
        with self.worker(stuck_inference) as worker:
            with self.assertRaisesRegex(PoseWorkerError, "inference timed out"):
                worker.infer(np.zeros((2, 3)), 1, poll=lambda: polls.append(monotonic()))
            self.assert_stopped(worker)
        self.assertGreaterEqual(len(polls), 3)

    def test_large_frame_send_cannot_block_timeout_if_child_never_receives(self):
        with self.worker(stuck_before_receiving_frame) as worker:
            started = monotonic()
            with self.assertRaisesRegex(PoseWorkerError, "inference timed out"):
                worker.infer(np.zeros((1080, 1920, 3), dtype=np.uint8), 1)
            self.assertLess(monotonic() - started, 3)
            self.assert_stopped(worker)

    def test_child_crashes_are_readable_and_leave_no_worker(self):
        for target in (crash_initialization, crash_inference):
            with self.subTest(target=target), self.worker(target) as worker:
                with self.assertRaisesRegex(PoseWorkerError, "process (disconnected|exited)"):
                    worker.infer(np.zeros((2, 3)), 1)
                self.assert_stopped(worker)

    def test_child_errors_are_readable_and_cleanup(self):
        for target, message in ((error_target, "model file is invalid"),
                                (inference_error_target, "camera frame is invalid")):
            with self.subTest(target=target), self.worker(target) as worker:
                with self.assertRaisesRegex(PoseWorkerError, message):
                    worker.infer(np.zeros((2, 3)), 1)
                self.assert_stopped(worker)

    def test_poll_cancellation_preserves_the_same_exception_and_stops_worker(self):
        stopped = UserStopped("Q pressed")
        callbacks = []

        def cancel():
            callbacks.append(True)
            if len(callbacks) >= 3:
                raise stopped

        with self.worker(stuck_initialization) as worker:
            with self.assertRaises(UserStopped) as raised:
                worker.infer(np.zeros((2, 3)), 1, poll=cancel)
            self.assertIs(raised.exception, stopped)
            self.assert_stopped(worker)

    def test_poll_cancellation_during_inference_stops_the_busy_worker(self):
        with self.worker(echo_target) as worker:
            worker.infer(np.zeros((2, 3)), 1)
            stopped = InferenceCancelled(ord("q"))

            def cancel():
                raise stopped

            with self.assertRaises(InferenceCancelled) as raised:
                worker.infer(np.zeros((2, 3)), 2, poll=cancel)
            self.assertIs(raised.exception, stopped)
            self.assertEqual(raised.exception.key, ord("q"))
            self.assert_stopped(worker)

    def test_result_for_the_wrong_request_is_rejected_and_stops_worker(self):
        with self.worker(wrong_request_target) as worker:
            with self.assertRaisesRegex(PoseWorkerError, "wrong frame"):
                worker.infer(np.zeros((2, 3)), 1)
            self.assert_stopped(worker)

    def test_slow_cold_start_has_a_separate_budget_from_inference(self):
        with self.worker(slow_start_target) as worker:
            started = monotonic()
            self.assertEqual(worker.infer(np.ones((2, 3)), 1), [6, 1, 4])
            self.assertGreaterEqual(monotonic() - started, 0.25)
        self.assert_stopped(worker)

    def test_next_infer_can_rebuild_after_timeout(self):
        with TemporaryDirectory() as directory:
            marker = Path(directory) / "first-worker-started"
            with PoseWorker(marker, _target=retry_target, _ready_timeout=2,
                            _infer_timeout=0.15) as worker:
                with self.assertRaisesRegex(PoseWorkerError, "inference timed out"):
                    worker.infer(np.zeros((2, 3)), 1)
                self.assert_stopped(worker)
                self.assertEqual(worker.infer(np.ones((2, 3)), 2), [6, 2, 4])
            self.assert_stopped(worker)

    def test_terminate_resistant_worker_is_killed_with_bounded_cleanup(self):
        with self.worker(ignores_terminate_target) as worker:
            started = monotonic()
            with self.assertRaisesRegex(PoseWorkerError, "inference timed out"):
                worker.infer(np.zeros((2, 3)), 1)
            self.assertLess(monotonic() - started, 3)
            self.assert_stopped(worker)

    def test_reentrant_inference_is_rejected_and_outer_call_can_finish(self):
        with self.worker(echo_target) as worker:
            rejected = []

            def poll():
                try:
                    worker.infer(np.zeros((2, 3)), 0)
                except PoseWorkerError as error:
                    rejected.append(str(error))

            self.assertEqual(worker.infer(np.ones((2, 3)), 1, poll=poll), [6, 1, 4])
            self.assertTrue(rejected)
            self.assertTrue(all("already being processed" in message for message in rejected))

    def test_start_failure_is_readable_and_cleanup_is_safe(self):
        with self.worker(echo_target) as worker:
            with patch("multiprocessing.process.BaseProcess.start", side_effect=OSError("spawn unavailable")):
                with self.assertRaisesRegex(PoseWorkerError, "spawn unavailable"):
                    worker.infer(np.zeros((2, 3)), 1)
            self.assert_stopped(worker)

    def test_context_exit_reaps_the_process_and_is_idempotent(self):
        original = {process.pid for process in multiprocessing.active_children()}
        with self.worker(echo_target) as worker:
            worker.infer(np.zeros((2, 3)), 1)
            pid = worker._process.pid
        worker.close()
        self.assert_stopped(worker)
        remaining = {process.pid for process in multiprocessing.active_children()}
        self.assertNotIn(pid, remaining)
        self.assertEqual(remaining, original)


if __name__ == "__main__":
    unittest.main()
