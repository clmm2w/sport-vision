"""Spawn real child processes to verify bounded model failure and cancellation."""

import multiprocessing
import os
from pathlib import Path
import signal
from tempfile import TemporaryDirectory
from time import monotonic, sleep
import unittest
from unittest.mock import MagicMock, Mock, call, patch

import numpy as np

from sport_vision.vision.pose_worker import (
    InferenceCancelled,
    PoseWorker,
    PoseWorkerError,
    _model_process,
)


def echo_target(connection, model, num_poses):
    connection.send(("ready", None))
    while True:
        _, request_id, frame, timestamp_ms = connection.recv()
        connection.send(("result", request_id, [int(frame.sum()), timestamp_ms, num_poses]))


def geometry_target(connection, model, num_poses):
    from sport_vision.exercises.situp_counter import Landmark

    connection.send(("ready", None))
    while True:
        _, request_id, frame, _ = connection.recv()
        height, width = frame.shape[:2]
        if max(height, width) > 1280:
            raise ValueError("识别输入没有缩小")
        connection.send(("result", request_id, [[Landmark(width * 0.25, height * 0.75, 0.9)]]))


class PoseScalingTests(unittest.TestCase):
    def test_large_landscape_and_portrait_coordinates_map_back_to_original(self):
        with PoseWorker("unused", _target=geometry_target) as worker:
            for height, width in ((1440, 2560), (2561, 1441)):
                point = worker.infer(np.zeros((height, width, 3), np.uint8), 1)[0][0]
                self.assertAlmostEqual(point.x, width * 0.25)
                self.assertAlmostEqual(point.y, height * 0.75)
                self.assertEqual(point.visibility, 0.9)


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
    connection.send(("error", "Runtime错误：model file is invalid"))


def inference_error_target(connection, model, num_poses):
    connection.send(("ready", None))
    connection.recv()
    connection.send(("error", "Value错误：camera frame is invalid"))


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
        return PoseWorker(
            "fake-model", _target=target, _ready_timeout=2, _infer_timeout=0.15, **kwargs
        )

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

    def test_model_process_uses_gpu_preferred_adapter_for_multiple_situp_candidates(self):
        frame = np.zeros((2, 3, 3), dtype=np.uint8)
        connection = Mock()
        connection.recv.side_effect = [("infer", 2, frame, 160), EOFError]
        context = MagicMock()
        detector = context.__enter__.return_value
        detector.backend = {"provider": "DmlExecutionProvider"}
        poses = [[(10, 15, 0.9)], [(50, 20, 0.8)]]
        detector.detect.return_value = poses
        with patch(
            "sport_vision.vision.single_pose.SinglePoseDetector", return_value=context
        ) as create:
            _model_process(connection, "fake-model", 4, situp_candidates=True)
        create.assert_called_once_with(Path("fake-model"), num_poses=4)
        detector.detect.assert_called_once_with(frame, 160)
        self.assertEqual(
            connection.send.call_args_list,
            [call(("ready", detector.backend)), call(("result", 2, poses))],
        )
        connection.close.assert_called_once()

    def test_initialization_timeout_stops_process_and_keeps_polling(self):
        polls = []
        worker = PoseWorker(
            "fake-model", _target=stuck_initialization, _ready_timeout=0.15, _infer_timeout=0.15
        )
        started = monotonic()
        with worker, self.assertRaisesRegex(PoseWorkerError, "初始化超时"):
            worker.infer(np.zeros((2, 3)), 1, poll=lambda: polls.append(monotonic()))
        self.assertLess(monotonic() - started, 2)
        self.assertGreaterEqual(len(polls), 3)
        self.assert_stopped(worker)

    def test_inference_timeout_stops_process_and_keeps_polling(self):
        polls = []
        with self.worker(stuck_inference) as worker:
            with self.assertRaisesRegex(PoseWorkerError, "推理超时"):
                worker.infer(np.zeros((2, 3)), 1, poll=lambda: polls.append(monotonic()))
            self.assert_stopped(worker)
        self.assertGreaterEqual(len(polls), 3)

    def test_large_frame_send_cannot_block_timeout_if_child_never_receives(self):
        with self.worker(stuck_before_receiving_frame) as worker:
            started = monotonic()
            with self.assertRaisesRegex(PoseWorkerError, "推理超时"):
                worker.infer(np.zeros((1080, 1920, 3), dtype=np.uint8), 1)
            self.assertLess(monotonic() - started, 3)
            self.assert_stopped(worker)

    def test_child_crashes_are_readable_and_leave_no_worker(self):
        for target in (crash_initialization, crash_inference):
            with self.subTest(target=target), self.worker(target) as worker:
                with self.assertRaisesRegex(PoseWorkerError, "进程.*(断开|退出)"):
                    worker.infer(np.zeros((2, 3)), 1)
                self.assert_stopped(worker)

    def test_child_errors_are_readable_and_cleanup(self):
        for target, message in (
            (error_target, "model file is invalid"),
            (inference_error_target, "camera frame is invalid"),
        ):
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
            with self.assertRaisesRegex(PoseWorkerError, "与请求画面不符"):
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
            with PoseWorker(
                marker, _target=retry_target, _ready_timeout=2, _infer_timeout=0.15
            ) as worker:
                with self.assertRaisesRegex(PoseWorkerError, "推理超时"):
                    worker.infer(np.zeros((2, 3)), 1)
                self.assert_stopped(worker)
                self.assertEqual(worker.infer(np.ones((2, 3)), 2), [6, 2, 4])
            self.assert_stopped(worker)

    def test_terminate_resistant_worker_is_killed_with_bounded_cleanup(self):
        with self.worker(ignores_terminate_target) as worker:
            started = monotonic()
            with self.assertRaisesRegex(PoseWorkerError, "推理超时"):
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
            self.assertTrue(all("正在进行姿态识别" in message for message in rejected))

    def test_start_failure_is_readable_and_cleanup_is_safe(self):
        with self.worker(echo_target) as worker:
            with patch(
                "multiprocessing.process.BaseProcess.start",
                side_effect=OSError("spawn unavailable"),
            ):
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
