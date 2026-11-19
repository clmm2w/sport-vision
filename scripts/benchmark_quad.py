"""使用同一段本地有人录像对比四路旧 CPU 与单人显卡推理；不连接摄像头。"""

from concurrent.futures import ThreadPoolExecutor
import json
import multiprocessing
from pathlib import Path
from threading import Barrier
from time import perf_counter

import av
import cv2
import numpy as np

from sport_vision.common.paths import DEFAULT_MODEL
from sport_vision.common.ui_text import ChineseArgumentParser
from sport_vision.vision.pose_worker import PoseWorker


def run_case(frames: list, people: int, max_side: int) -> dict:
    barrier = Barrier(4, timeout=45)

    def lane(index: int) -> dict:
        with PoseWorker(
            DEFAULT_MODEL, num_poses=people, _max_side=max_side, _ready_timeout=30, _infer_timeout=2
        ) as worker:
            worker.infer(frames[0], 0)
            barrier.wait()
            latencies, detected = [], 0
            started = perf_counter()
            for i, frame in enumerate(frames):
                before = perf_counter()
                poses = worker.infer(frame, (i + 1) * 20)
                latencies.append((perf_counter() - before) * 1000)
                detected += bool(poses)
            elapsed = perf_counter() - started
            return dict(
                lane=index + 1,
                fps=len(frames) / elapsed,
                median_ms=float(np.median(latencies)),
                p95_ms=float(np.percentile(latencies, 95)),
                detected_frames=detected,
                frames=len(frames),
                backend=worker.backend,
            )

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lane, range(4)))
    return dict(lanes=results, mean_fps=float(np.mean([row["fps"] for row in results])))


def main() -> int:
    multiprocessing.freeze_support()
    parser = ChineseArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True, help="本地测试录像")
    parser.add_argument("--frames", type=int, default=60, help="每路测试帧数")
    parser.add_argument("--skip", type=int, default=50, help="跳过开头帧数")
    parser.add_argument("--report", type=Path, required=True, help="新的 JSON 测试报告路径")
    args = parser.parse_args()
    if args.frames < 2 or args.skip < 0 or args.report.exists():
        parser.error("帧数至少为 2，跳过帧数不能为负，报告文件不能已存在。")
    frames = []
    with av.open(str(args.video)) as stream:
        for i, item in enumerate(stream.decode(video=0)):
            if i < args.skip:
                continue
            image = item.to_ndarray(format="bgr24")
            height, width = image.shape[:2]
            ratio = min(1, 1280 / max(width, height))
            frames.append(cv2.resize(image, (round(width * ratio), round(height * ratio))))
            if len(frames) >= args.frames:
                break
    if len(frames) < 2:
        parser.error("录像没有足够的测试画面。")
    results = {}
    for name, people, size in (("原四人检测CPU", 4, 1280), ("单人显卡", 1, 960)):
        print(f"正在测试：{name}", flush=True)
        results[name] = run_case(frames, people, size)
        print(json.dumps(results[name], ensure_ascii=False), flush=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    if multiprocessing.active_children():
        raise RuntimeError("性能测试退出后仍有识别进程。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
