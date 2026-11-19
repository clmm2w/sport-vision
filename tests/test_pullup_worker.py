"""Verify isolated pull-up tracking and complete UI snapshots."""

from dataclasses import FrozenInstanceError
import json
from multiprocessing.shared_memory import SharedMemory
import os
from time import monotonic, sleep
import unittest

import numpy as np

from sport_vision.camera.camera_frames import CameraFrame
from sport_vision.exercises.pullup_session import Observation, PullUpConfig
from sport_vision.vision.pullup_vision import BarLine
from sport_vision.vision.pullup_worker import (
    BarSnapshot,
    PullUpAnalysis,
    PullUpSnapshot,
    QueuedPullUpVision,
    _observe_request,
    _SharedFrame,
)


class FrameProbe:
    def observe(self, frame, timestamp_ms, now, *, running=False):
        return int(frame[0, 0, 0]), frame.flags.writeable


def inspect_target(connection, model, num_poses):
    calibration = None
    requests = 0
    backend = (
        {"provider": "DmlExecutionProvider", "device": "测试显卡"}
        if json.loads(model)["prefer_gpu"]
        else {"provider": "CPUExecutionProvider", "device": "CPU"}
    )
    connection.send(("ready", backend))
    while True:
        _, request_id, request, timestamp_ms = connection.recv()
        requests += 1
        if request.calibration is not None:
            calibration = request.calibration
        value, writeable = _observe_request(FrameProbe(), request, timestamp_ms)
        if value == 9:
            sleep(60)
        line, reference, region = calibration
        # Report exact request context through an ordinary observation.
        shared = request.frame.name if isinstance(request.frame, _SharedFrame) else ""
        issue = (
            f"{request.now}:{request.running}:{request.calibration is not None}:{requests}:"
            f"{shared}:{value}:{writeable}:{os.getpid()}"
        )
        analysis = PullUpAnalysis(
            Observation(present=True, issue=issue),
            PullUpSnapshot(
                BarSnapshot(line, reference.shape[:2], region=region),
                (timestamp_ms, request.now),
                (timestamp_ms,),
            ),
        )
        connection.send(("result", request_id, analysis))


class PullUpWorkerTests(unittest.TestCase):
    def wait_result(self, vision, timeout=10):
        deadline = monotonic() + timeout
        while monotonic() < deadline:
            result = vision.take_result()
            if result is not None:
                result.raise_for_error()
                return result
            sleep(0.005)
        self.fail("未及时收到引体向上识别结果")

    def worker(self):
        return QueuedPullUpVision(
            "pose",
            "face",
            PullUpConfig(),
            prefer_gpu=True,
            _target=inspect_target,
            _ready_timeout=8,
            _infer_timeout=2,
        )

    def frame(self, value=1):
        return np.full((90, 120, 3), value, np.uint8)

    def test_result_keeps_camera_pts_and_publishes_only_complete_snapshots(self):
        with self.worker() as vision:
            frame = self.frame()
            sample = CameraFrame(
                10.5,
                frame,
                received_at=11.0,
                stream_id=2,
                sequence=40,
                source_pts=945000,
                time_base="1/90000",
            )
            line = BarLine(5, 20, 115, 20)
            region = (10, 5, 110, 85)
            vision.set_bar(line, frame, region=region)
            vision.submit(frame, 1500, 1.5, running=True, metadata=sample)
            self.assertIsNone(vision.chin)
            result = self.wait_result(vision)
            self.assertIs(result.frame, frame)
            self.assertIs(result.metadata, sample)
            self.assertEqual(result.metadata.source_pts, 945000)
            self.assertEqual(vision.stats["backend"]["provider"], "DmlExecutionProvider")
            self.assertEqual(
                result.poses.observation.issue.split(":")[:4], ["1.5", "True", "True", "1"]
            )
            self.assertNotEqual(int(result.poses.observation.issue.split(":")[-1]), os.getpid())
            self.assertEqual(vision.chin, (1500, 1.5))
            self.assertEqual(vision.landmarks, (1500,))
            self.assertEqual(vision.bar.line, line)
            self.assertEqual(vision.bar.region, region)
            with self.assertRaises(FrozenInstanceError):
                vision.bar.failed = True

    def test_calibration_image_is_sent_once_per_child_and_again_after_reset(self):
        with self.worker() as vision:
            frame = self.frame()
            vision.set_bar(BarLine(5, 20, 115, 20), frame)
            for stamp, expected in ((100, "True"), (200, "False")):
                vision.submit(frame, stamp, stamp / 1000)
                result = self.wait_result(vision)
                self.assertEqual(result.poses.observation.issue.split(":")[2], expected)
            vision.reset()
            self.assertIsNone(vision.chin)
            self.assertIsNone(vision.landmarks)
            vision.submit(frame, 1, 0.001)
            result = self.wait_result(vision)
            self.assertEqual(result.poses.observation.issue.split(":")[2:4], ["True", "1"])
            self.assertEqual(result.timestamp_ms, 1)

    def test_large_frames_reuse_read_only_shared_memory_and_release_it_on_close(self):
        with self.worker() as vision:
            frame = np.full((720, 1280, 3), 4, np.uint8)
            vision.set_bar(BarLine(100, 100, 1000, 100), frame)
            vision.submit(frame, 1, 0.001)
            first = self.wait_result(vision)
            name, value, writeable = first.poses.observation.issue.split(":")[4:7]
            self.assertTrue(name)
            self.assertEqual((value, writeable), ("4", "False"))
            self.assertIs(first.frame, frame)
            later = np.full_like(frame, 5)
            vision.submit(later, 2, 0.002)
            second = self.wait_result(vision)
            self.assertEqual(second.poses.observation.issue.split(":")[4:7], [name, "5", "False"])
            self.assertIs(second.frame, later)
            self.assertEqual(int(frame[0, 0, 0]), 4)
        with self.assertRaises(FileNotFoundError):
            SharedMemory(name=name).close()

    def test_recalibration_discards_busy_old_tracker_and_returns_new_line(self):
        with self.worker() as vision:
            frame = self.frame()
            vision.set_bar(BarLine(5, 20, 115, 20), frame)
            vision.submit(frame, 1, 0.001)
            self.wait_result(vision)
            vision.submit(self.frame(9), 2, 0.002)
            deadline = monotonic() + 1
            while not vision.stats["in_flight"] and monotonic() < deadline:
                sleep(0.005)
            new_line = BarLine(5, 30, 115, 30)
            new_region = (12, 10, 106, 88)
            vision.set_bar(new_line, frame, region=new_region)
            self.assertIsNone(vision.chin)
            vision.submit(frame, 3, 0.003)
            result = self.wait_result(vision)
            self.assertEqual(result.timestamp_ms, 3)
            self.assertEqual(vision.bar.line, new_line)
            self.assertEqual(vision.bar.region, new_region)
            self.assertEqual(vision.stats["stale"], 1)

    def test_reconnect_invalidation_blocks_requests_until_teacher_remarks_bar(self):
        with self.worker() as vision:
            frame = self.frame()
            self.assertIsNone(vision.submit(frame, 1, 0.001))
            vision.set_bar(BarLine(5, 20, 115, 20), frame)
            vision.invalidate("摄像头已重新连接，请重新标记横杠")
            self.assertTrue(vision.bar.failed)
            self.assertIn("重新连接", vision.bar.issue)
            self.assertIsNone(vision.submit(frame, 2, 0.002))
            vision.set_bar(BarLine(5, 30, 115, 30), frame)
            vision.submit(frame, 3, 0.003)
            self.wait_result(vision)
            self.assertFalse(vision.bar.failed)

    def test_native_inference_cannot_block_close(self):
        vision = self.worker()
        try:
            frame = self.frame()
            vision.set_bar(BarLine(5, 20, 115, 20), frame)
            vision.submit(frame, 1, 0.001)
            self.wait_result(vision)
            vision.submit(self.frame(9), 2, 0.002)
            deadline = monotonic() + 1
            while not vision.stats["in_flight"] and monotonic() < deadline:
                sleep(0.005)
            started = monotonic()
            vision.close()
            self.assertLess(monotonic() - started, 2)
            self.assertIsNone(vision._queue._worker._process)
        finally:
            vision.close()


if __name__ == "__main__":
    unittest.main()
