"""不连接摄像头，检查两项运动的真实模型子进程能否初始化和收尾。"""

import multiprocessing
from threading import Event
from time import monotonic

import numpy as np

from sport_vision.common.paths import DEFAULT_FACE_MODEL, DEFAULT_MODEL
from sport_vision.exercises.pullup_session import PullUpConfig
from sport_vision.vision.pose_worker import QueuedPoseWorker
from sport_vision.vision.pullup_vision import BarLine
from sport_vision.vision.pullup_worker import QueuedPullUpVision


def _wait(worker, seconds: float = 20):
    deadline = monotonic() + seconds
    pause = Event()
    while monotonic() < deadline:
        result = worker.take_result()
        if result is not None:
            result.raise_for_error()
            return result
        pause.wait(0.02)
    raise RuntimeError("模型检查超时，请查看系统负载和模型文件。")


def main() -> int:
    multiprocessing.freeze_support()
    if not DEFAULT_MODEL.is_file() or not DEFAULT_FACE_MODEL.is_file():
        print("模型文件不完整，请先按安装说明下载人体和面部模型。")
        return 1
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    with QueuedPoseWorker(DEFAULT_MODEL, situp_candidates=True, _max_side=960) as worker:
        worker.submit(frame, 0, metadata="仰卧起坐模型检查")
        result = _wait(worker)
        if result.metadata != "仰卧起坐模型检查":
            raise RuntimeError("人体模型响应与请求不匹配。")
        situp_device = worker.stats["backend"]["device"]
    print(f"仰卧起坐人体模型（{situp_device}）：初始化、推理和进程清理通过。")
    with QueuedPullUpVision(DEFAULT_MODEL, DEFAULT_FACE_MODEL, PullUpConfig()) as worker:
        worker.set_bar(BarLine(100, 120, 540, 120), frame, region=(80, 80, 560, 400))
        worker.submit(frame, 0, 0.0, metadata="引体向上模型检查")
        result = _wait(worker)
        if result.metadata != "引体向上模型检查":
            raise RuntimeError("引体向上模型响应与请求不匹配。")
        pullup_device = worker.stats["backend"]["device"]
    print(f"引体向上人体及面部模型（人体推理：{pullup_device}）：初始化、推理和进程清理通过。")
    print("本检查不连接摄像头，不验证真实运动的计数准确度。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
