"""使用本地合成视频检查真实取流、模型、录像和客户端归档，不连接摄像头。"""

from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock
from time import monotonic
from typing import Any
import multiprocessing

import av
import numpy as np

from sport_vision.application.controller import ControllerServices, StationController
from sport_vision.camera.camera_feed import CameraFeed
from sport_vision.camera.network_feed import read_network
from sport_vision.media.playback import VideoPlayback
from sport_vision.storage.client_records import ClientRecords


def _video(path: Path) -> None:
    with av.open(str(path), "w") as output:
        stream = output.add_stream("libx264", rate=20)
        stream.width, stream.height, stream.pix_fmt = 640, 360, "yuv420p"
        stream.options = {"preset": "ultrafast", "g": "10", "bf": "0"}
        for index in range(500):
            image = np.full((360, 640, 3), 35 + index % 25, np.uint8)
            frame = av.VideoFrame.from_ndarray(image, format="bgr24")
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)


class _Status:
    def __init__(self) -> None:
        self.value: dict[str, Any] = {}
        self.errors: list[str] = []
        self.lock = Lock()
        self.closed = Event()

    def receive(self, kind: str, value: Any) -> None:
        if kind == "state":
            with self.lock:
                self.value = value
        elif kind == "error":
            self.errors.append(value)
        elif kind == "closed":
            self.closed.set()

    def wait(self, predicate: Callable[[dict], bool], timeout: float = 15) -> dict:
        deadline = monotonic() + timeout
        pause = Event()
        while monotonic() < deadline:
            with self.lock:
                value = self.value.copy()
            if predicate(value):
                return value
            if self.closed.is_set():
                raise RuntimeError("客户端提前关闭：" + "；".join(self.errors))
            pause.wait(0.02)
        raise RuntimeError("客户端检查超时：" + str(value.get("feedback")) + "；".join(self.errors))


def main() -> int:
    multiprocessing.freeze_support()
    with TemporaryDirectory(prefix="sport-vision-client-") as temporary:
        folder = Path(temporary)
        source = folder / "合成测试源.mp4"
        _video(source)

        class ReplayFeed(CameraFeed):
            def _read(self) -> None:
                read_network(self, source=source, realtime=True)

        status = _Status()
        controller = StationController(
            status.receive, folder / "client", services=ControllerServices(feed=ReplayFeed)
        )
        try:
            controller.command(
                "connect", source="rtsp://replay.invalid/stream", device_name="合成回放"
            )
            status.wait(lambda state: state.get("model_ready"))
            for exercise in ("situp", "pullup"):
                if exercise == "pullup":
                    controller.command("set_exercise", exercise=exercise)
                    status.wait(lambda state: state.get("exercise") == exercise)
                    controller.command(
                        "set_bar", line=[100, 100, 540, 100], region=[80, 60, 560, 350]
                    )
                    status.wait(
                        lambda state: state.get("model_ready") and not state.get("bar_required")
                    )
                controller.command("prepare", speech_enabled=False)
                prepared = status.wait(lambda state: bool(state.get("attempt")))
                attempt_id = prepared["attempt"]["attempt_id"]
                Event().wait(1.0)
                controller.command("stop")
                final = status.wait(lambda state: state.get("can_next"))
                record = final["attempt"]
                if record["attempt_id"] != attempt_id or record["count"] is not None:
                    raise RuntimeError("合成空画面的未开测记录错误。")
                if not record["video_path"] or record["video_error"]:
                    raise RuntimeError("合成回放录像未完整保存：" + record["video_error"])
                with VideoPlayback(Path(record["video_path"])) as playback:
                    playback.seek(0)
                print(
                    f"{'仰卧起坐' if exercise == 'situp' else '引体向上'}：准备录像、未开测取消、归档与回放通过。"
                )
                controller.command("next")
                status.wait(lambda state: state.get("attempt") is None)
                if exercise == "situp":
                    status.wait(lambda state: state.get("model_ready"))
            records = ClientRecords(folder / "client" / "records.sqlite3").list_attempts()
            if len(records) != 2 or len({record["video_path"] for record in records}) != 2:
                raise RuntimeError("两轮录像或测试记录没有独立保存。")
        finally:
            controller.close()
            if not status.closed.wait(15):
                raise RuntimeError("客户端未完成后台收尾。")
            controller._thread.join(timeout=2)
        print("本检查使用真实模型和本地合成视频，不验证海康现场连接或动作计数准确度。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
