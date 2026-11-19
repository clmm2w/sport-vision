"""四路本地原始录像按原速回放，检查真实解码、预览缩放和显卡推理。"""

import json
import multiprocessing
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock
from time import monotonic

from sport_vision.application.controller import ControllerServices, StationController
from sport_vision.application.quad_controller import QuadController
from sport_vision.camera.camera_feed import CameraFeed
from sport_vision.camera.network_feed import read_network
from sport_vision.common.ui_text import ChineseArgumentParser


def main() -> int:
    multiprocessing.freeze_support()
    parser = ChineseArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True, help="至少十秒的本地原始录像")
    parser.add_argument("--report", type=Path, required=True, help="新的 JSON 报告路径")
    args = parser.parse_args()
    if args.report.exists():
        parser.error("报告文件已存在，请指定新路径。")

    class ReplayFeed(CameraFeed):
        def _read(self):
            read_network(self, source=args.video, realtime=True)

    lock, closed = Lock(), Event()
    status, errors = {}, []

    def receive(kind, value):
        nonlocal status
        if kind == "state":
            with lock:
                status = value
        elif kind == "error":
            errors.append(value)
        elif kind == "closed":
            closed.set()

    with TemporaryDirectory(prefix="sport-vision-capture-") as temporary:
        group = QuadController(
            receive,
            Path(temporary),
            station_factory=lambda callback, **kw: StationController(
                callback, services=ControllerServices(feed=ReplayFeed), **kw
            ),
        )
        samples = []
        try:
            group.command(
                "connect",
                lanes=[
                    dict(source=f"rtsp://capture-{i}.invalid/stream", device_key=str(i))
                    for i in range(4)
                ],
            )
            deadline = monotonic() + 20
            while monotonic() < deadline:
                with lock:
                    latest = dict(status)
                if latest.get("can_prepare"):
                    break
                Event().wait(0.05)
            else:
                raise RuntimeError("四路预热失败：" + "；".join(errors))
            for _ in range(5):
                Event().wait(0.5)
                with lock:
                    latest = dict(status)
                rows = [
                    {
                        key: row.get(key)
                        for key in (
                            "receive_fps",
                            "detection_fps",
                            "decode_backend",
                            "inference_backend",
                            "width",
                            "height",
                            "connected",
                        )
                    }
                    for row in latest["lanes"]
                ]
                samples.append(rows)
                print(json.dumps(rows, ensure_ascii=False), flush=True)
        finally:
            group.close()
            if not closed.wait(20):
                raise RuntimeError("四路采集未正常退出。")
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(dict(samples=samples, errors=errors), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        if errors:
            raise RuntimeError("；".join(errors))
        if multiprocessing.active_children():
            raise RuntimeError("采集测试退出后仍有识别子进程。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
