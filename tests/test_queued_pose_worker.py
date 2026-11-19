"""Check newest-frame scheduling without weakening process isolation."""

import multiprocessing
from threading import Event
from time import monotonic, sleep
import unittest

import numpy as np

from sport_vision.vision.pose_worker import PoseWorkerError, QueuedPoseWorker


class ControlledWorker:
    def __init__(self, timestamps, errors=None):
        self.gates = {timestamp: Event() for timestamp in timestamps}
        self.calls = []
        self.errors = errors or {}
        self.closed = 0

    def infer(self, frame, timestamp_ms, poll=None):
        self.calls.append(timestamp_ms)
        while not self.gates[timestamp_ms].wait(0.005):
            poll()
        poll()
        if timestamp_ms in self.errors:
            raise self.errors[timestamp_ms]
        return [int(frame.sum()), timestamp_ms]

    def close(self):
        self.closed += 1


def stuck_initialization(connection, model, num_poses):
    sleep(60)


def echo_target(connection, model, num_poses):
    connection.send(("ready", None))
    try:
        while True:
            _, request_id, frame, timestamp_ms = connection.recv()
            connection.send(("result", request_id, [int(frame.sum()), timestamp_ms]))
    except EOFError:
        pass


class QueuedPoseWorkerTests(unittest.TestCase):
    def wait_for(self, condition, timeout=2):
        deadline = monotonic() + timeout
        while monotonic() < deadline:
            value = condition()
            if value:
                return value
            sleep(0.005)
        self.fail("未及时收到预期的识别队列状态")

    def frame(self, value=1):
        return np.full((2, 3), value, np.uint8)

    def test_model_can_be_slow_while_submission_and_result_poll_remain_nonblocking(self):
        model = ControlledWorker([10, 20, 30])
        frames = [self.frame(value) for value in (1, 2, 3)]
        metadata = {"source_pts": 123, "time_base": (1, 90000), "stream_id": 4}
        with QueuedPoseWorker(_worker=model) as worker:
            first_id = worker.submit(frames[0], 10, metadata)
            self.wait_for(lambda: model.calls == [10])
            started = monotonic()
            worker.submit(frames[1], 20, {"source_pts": 456})
            last_id = worker.submit(frames[2], 30, {"source_pts": 789})
            self.assertIsNone(worker.take_result())
            self.assertLess(monotonic() - started, 0.2)
            self.assertEqual(worker.stats["skipped"], 1)
            self.assertEqual(worker.stats["in_flight_timestamp_ms"], 10)
            self.assertEqual(worker.stats["pending_timestamp_ms"], 30)
            model.gates[10].set()
            result = self.wait_for(worker.take_result)
            result.raise_for_error()
            self.assertEqual(result.request_id, first_id)
            self.assertIs(result.frame, frames[0])
            self.assertIs(result.metadata, metadata)
            self.assertEqual(result.timestamp_ms, 10)
            self.assertEqual(result.poses, [6, 10])
            self.assertLessEqual(result.submitted_at, result.started_at)
            self.assertLessEqual(result.started_at, result.finished_at)
            model.gates[30].set()
            result = self.wait_for(worker.take_result)
            self.assertEqual(result.request_id, last_id)
            self.assertIs(result.frame, frames[2])
            self.assertEqual(result.metadata["source_pts"], 789)
            self.assertEqual(model.calls, [10, 30])
            self.assertEqual(worker.stats["completed"], 2)
            self.assertIsNone(worker.take_result())

    def test_unread_completed_result_is_not_overwritten_by_a_faster_model(self):
        model = ControlledWorker([1, 2, 3])
        with QueuedPoseWorker(_worker=model) as worker:
            worker.submit(self.frame(), 1)
            self.wait_for(lambda: model.calls == [1])
            worker.submit(self.frame(2), 2)
            model.gates[1].set()
            model.gates[2].set()
            model.gates[3].set()
            self.wait_for(lambda: worker.stats["result_ready"])
            worker.submit(self.frame(3), 3)
            sleep(0.03)
            self.assertEqual(model.calls, [1])
            self.assertEqual(worker.take_result().timestamp_ms, 1)
            self.assertEqual(self.wait_for(worker.take_result).timestamp_ms, 3)
            self.assertEqual(model.calls, [1, 3])

    def test_flush_cancels_active_discards_waiting_and_preserves_new_generation(self):
        model = ControlledWorker([10, 20, 1])
        with QueuedPoseWorker(_worker=model) as worker:
            worker.submit(self.frame(), 10, "旧连接")
            self.wait_for(lambda: model.calls == [10])
            worker.submit(self.frame(), 20, "旧连接")
            generation = worker.flush()
            self.assertFalse(worker.pending_before(100))
            worker.submit(self.frame(5), 1, "新连接")
            model.gates[1].set()
            result = self.wait_for(worker.take_result)
            self.assertEqual(result.generation, generation)
            self.assertEqual(result.metadata, "新连接")
            self.assertEqual(result.poses, [30, 1])
            self.assertEqual(model.calls, [10, 1])
            self.assertEqual(worker.stats["skipped"], 1)
            self.assertEqual(worker.stats["stale"], 1)
            self.assertGreaterEqual(model.closed, 1)
            self.assertIsNone(worker.take_result())

    def test_flush_discards_ready_result_and_resets_model_timestamp_history(self):
        model = ControlledWorker([100, 1])
        model.gates[100].set()
        model.gates[1].set()
        with QueuedPoseWorker(_worker=model) as worker:
            worker.submit(self.frame(), 100)
            self.wait_for(lambda: worker.stats["result_ready"])
            worker.flush()
            self.assertIsNone(worker.take_result())
            worker.submit(self.frame(), 1)
            result = self.wait_for(worker.take_result)
            self.assertEqual(result.timestamp_ms, 1)
            self.assertEqual(result.generation, 1)
            self.assertEqual(model.closed, 1)

    def test_round_flush_discards_old_work_without_restarting_the_model(self):
        model = ControlledWorker([10, 20, 30])
        with QueuedPoseWorker(_worker=model) as worker:
            worker.submit(self.frame(), 10, "上一位")
            self.wait_for(lambda: model.calls == [10])
            worker.submit(self.frame(), 20, "上一位")
            generation = worker.flush(reset_model=False)
            self.assertFalse(worker.pending_before(100))
            worker.submit(self.frame(5), 30, "下一位")
            model.gates[10].set()
            model.gates[30].set()
            result = self.wait_for(worker.take_result)
            self.assertEqual(result.generation, generation)
            self.assertEqual(result.metadata, "下一位")
            self.assertEqual(result.poses, [30, 30])
            self.assertEqual(model.calls, [10, 30])
            self.assertEqual(model.closed, 0)
            self.assertEqual(worker.stats["stale"], 1)
            worker.flush()
            model.gates[20].set()
            worker.submit(self.frame(), 20, "重连")
            self.assertEqual(self.wait_for(worker.take_result).timestamp_ms, 20)
            self.assertEqual(model.closed, 1)

    def test_cutoff_drains_active_waiting_and_ready_results(self):
        model = ControlledWorker([100, 200])
        with QueuedPoseWorker(_worker=model) as worker:
            worker.submit(self.frame(), 100)
            self.wait_for(lambda: model.calls == [100])
            worker.submit(self.frame(), 200)
            self.assertFalse(worker.pending_before(99))
            self.assertTrue(worker.pending_before(100))
            self.assertTrue(worker.pending_before(200))
            model.gates[100].set()
            self.wait_for(lambda: worker.stats["result_ready"])
            self.assertTrue(worker.pending_before(100))
            self.assertEqual(worker.take_result().timestamp_ms, 100)
            self.assertFalse(worker.pending_before(100))
            self.assertTrue(worker.pending_before(200))
            model.gates[200].set()
            self.assertEqual(self.wait_for(worker.take_result).timestamp_ms, 200)
            self.assertFalse(worker.pending_before(200))

    def test_model_error_keeps_request_context_and_clears_pending_work(self):
        failure = PoseWorkerError("姿态识别推理超时，请重测。")
        model = ControlledWorker([1, 2, 3], {1: failure})
        with QueuedPoseWorker(_worker=model) as worker:
            frame = self.frame()
            worker.submit(frame, 1, "失败帧")
            self.wait_for(lambda: model.calls == [1])
            worker.submit(self.frame(), 2)
            model.gates[1].set()
            result = self.wait_for(worker.take_result)
            self.assertIs(result.error, failure)
            self.assertIs(result.frame, frame)
            self.assertEqual(result.metadata, "失败帧")
            with self.assertRaisesRegex(PoseWorkerError, "推理超时"):
                result.raise_for_error()
            self.assertEqual(worker.stats["errors"], 1)
            self.assertEqual(worker.stats["skipped"], 1)
            model.gates[3].set()
            worker.submit(self.frame(), 3)
            self.assertEqual(self.wait_for(worker.take_result).timestamp_ms, 3)
            self.assertEqual(model.calls, [1, 3])

    def test_unexpected_model_error_has_chinese_context(self):
        model = ControlledWorker([1], {1: ValueError("坏画面")})
        model.gates[1].set()
        with QueuedPoseWorker(_worker=model) as worker:
            worker.submit(self.frame(), 1)
            result = self.wait_for(worker.take_result)
            with self.assertRaisesRegex(PoseWorkerError, "姿态识别后台处理失败：坏画面"):
                result.raise_for_error()

    def test_real_process_is_reused_and_reaped_on_close(self):
        original = {process.pid for process in multiprocessing.active_children()}
        with QueuedPoseWorker("unused", _target=echo_target, _ready_timeout=2) as worker:
            worker.submit(self.frame(), 12, "摄像头帧")
            result = self.wait_for(worker.take_result, timeout=3)
            result.raise_for_error()
            self.assertEqual(result.poses, [6, 12])
            process = worker._worker._process
            generation = worker.flush(reset_model=False)
            worker.submit(self.frame(2), 34)
            result = self.wait_for(worker.take_result)
            self.assertEqual(result.poses, [12, 34])
            self.assertEqual(result.generation, generation)
            self.assertIs(worker._worker._process, process)
        worker.close()
        self.assertIsNone(worker._worker._process)
        self.assertFalse(worker._thread.is_alive())
        self.assertEqual({process.pid for process in multiprocessing.active_children()}, original)

    def test_close_interrupts_real_stuck_initialization_before_long_timeout(self):
        worker = QueuedPoseWorker(
            "unused", _target=stuck_initialization, _ready_timeout=30, _infer_timeout=30
        )
        try:
            worker.submit(self.frame(), 1)
            self.wait_for(lambda: worker.stats["in_flight"])
            started = monotonic()
            worker.close()
            self.assertLess(monotonic() - started, 2)
            self.assertFalse(worker._thread.is_alive())
            self.assertIsNone(worker._worker._process)
            self.assertIsNone(worker.take_result())
        finally:
            worker.close()

    def test_closed_queue_rejects_new_work_with_readable_message(self):
        model = ControlledWorker([1])
        worker = QueuedPoseWorker(_worker=model)
        worker.close()
        worker.close()
        with self.assertRaisesRegex(PoseWorkerError, "队列已关闭"):
            worker.submit(self.frame(), 1)
        self.assertEqual(model.calls, [])


if __name__ == "__main__":
    unittest.main()
