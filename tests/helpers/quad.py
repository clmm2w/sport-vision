"""四路确定性采集边界，控制器和动作规则仍使用真实实现。"""

from types import SimpleNamespace

import numpy as np

from sport_vision.application.controller import ControllerServices, StationController
from sport_vision.camera.camera_frames import CameraFrame
from sport_vision.vision.pose_worker import PoseResult
from tests.helpers.poses import core


class Clock:
    now = 100.0

    def __call__(self):
        return self.now


class Feed:
    def __init__(self, *args, **kwargs):
        self.latest, self.error, self.fps = None, "", 20.0

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


class Worker:
    def __init__(self, *args, **kwargs):
        self.options = kwargs
        self.stats = {"generation": 0, "skipped": 0}
        self.result = None

    def __enter__(self):
        return self

    def flush(self, *, reset_model=True):
        self.stats["generation"] += 1
        self.result = None

    def take_result(self):
        result, self.result = self.result, None
        return result

    def pending_before(self, _timestamp):
        return False

    def submit(self, *args, **kwargs):
        pass

    def close(self):
        pass


class ManualStation(StationController):
    def __init__(self, callback, *, clock, **kwargs):
        super().__init__(
            callback,
            services=ControllerServices(clock=clock, feed=Feed, situp_worker=Worker),
            start_thread=False,
            **kwargs,
        )
        self.sequence = 0
        self.reject_prepare = self.reject_arm = False
        self._initialize()
        self._publish(force=True)

    def command(self, name, **kwargs):
        token = kwargs.pop("command_token", None)
        accepted = False
        try:
            if (name == "prepare" and self.reject_prepare) or (
                name == "arm_group" and self.reject_arm
            ):
                raise ValueError("模拟准备被拒绝")
            self._dispatch(name, kwargs)
            accepted = True
        except ValueError as error:
            self._emit("error", str(error))
        if token:
            self._emit("command_done", dict(token=token, accepted=accepted))

    def frame(self, *, up=False, present=True):
        if self._feed is None:
            return
        self.sequence += 1
        now = self._clock()
        packet = CameraFrame(
            now,
            np.zeros((200, 300, 3), np.uint8),
            received_at=now,
            stream_id="stable",
            sequence=self.sequence,
        )
        self._feed.latest = packet
        # The stream identity is established by the first tick before inference.
        if self._stream_id is None:
            self._tick()
        worker = self._worker
        if worker:
            worker.result = PoseResult(
                self.sequence,
                worker.stats["generation"],
                packet[1],
                self.sequence * 50,
                packet,
                [core(up=up)] if present else [],
                None,
                now,
                now,
                now,
            )
        self._tick()
        self._publish(force=True)

    def close(self):
        self._dispose()
        self._emit("closed", None)


def speaker():
    return SimpleNamespace(busy=False, play=lambda text: None, __exit__=lambda *args: None)


class Bell:
    busy = False
    error = ""

    def __init__(self):
        self.plays = 0

    def play(self):
        self.plays += 1

    def close(self):
        self.busy = False
