"""循环实拍录像施加真实姿态推理负载，不产生学生成绩。"""

from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
import json
import logging
from math import isfinite
from pathlib import Path
import sqlite3
from threading import Event, Lock, Thread
from time import monotonic

import av

from sport_vision.common.diagnostics import exception_details, redact
from sport_vision.common.frame_rate import FrameRate
from sport_vision.common.paths import DEFAULT_MODEL
from sport_vision.vision.pose_worker import QueuedPoseWorker


class _VideoReadError(RuntimeError):
    """只标记素材读取失败，避免把模型故障当成坏录像跳过。"""


@dataclass
class ReplayInferenceServices:
    worker_factory: Callable = QueuedPoseWorker
    open_video: Callable = av.open
    clock: Callable = monotonic
    model: Path = DEFAULT_MODEL


class ReplayInferenceLoad:
    """回放、解码和推理调度均在独立线程，模型仍由既有子进程执行。"""

    STOP_SECONDS = 3.0
    RESULT_TIMEOUT = 20.0
    MAX_FPS = 50.0

    def __init__(self, video=None, *, data_dir: Path, services=None):
        self.data_dir = Path(data_dir)
        self._requested_video = Path(video).expanduser() if video else None
        self._is_playlist = (
            self._requested_video is not None and self._requested_video.suffix.lower() == ".json"
        )
        self._services = services or ReplayInferenceServices()
        self._clock = self._services.clock
        self._stop = Event()
        self._lock = Lock()
        self._thread = Thread(target=self._run, name="录像测试回放推理", daemon=True)
        self._started = False
        self._worker = None
        self._rate = FrameRate()
        self._preview = None
        self._preview_at = float("-inf")
        self._state = dict(
            video="",
            videos=[],
            playlist_label="",
            video_count=0,
            video_index=0,
            clips_completed=0,
            backend="",
            device="",
            frames=0,
            detected_frames=0,
            fps=0.0,
            loops=0,
            error="",
            ready=False,
            running=False,
        )

    @property
    def is_alive(self):
        worker_thread = getattr(self._worker, "_thread", None)
        return self._thread.is_alive() or (worker_thread is not None and worker_thread.is_alive())

    def start(self):
        with self._lock:
            if self._started:
                raise RuntimeError("回放推理已启动，不能重复开始。")
            if self._stop.is_set():
                raise RuntimeError("回放推理已关闭，请重新开始录像测试。")
            self._started = True
            self._state["running"] = True
        try:
            self._thread.start()
        except Exception:
            with self._lock:
                self._state["running"] = False
            raise

    def poll(self):
        with self._lock:
            state = dict(self._state)
            state["videos"] = list(self._state["videos"])
        state["fps"] = round(self._rate.value(self._clock()), 2) if state["running"] else 0.0
        return state

    def take_preview(self):
        """只保留最新已完成推理画面，不向界面排队积压帧。"""
        with self._lock:
            preview, self._preview = self._preview, None
        return preview

    def close(self):
        self._stop.set()
        if self._started and self._thread.ident is not None:
            self._thread.join(timeout=self.STOP_SECONDS)
        if self.is_alive:
            self._failure(RuntimeError("回放推理未能及时停止，请重启客户端。"))

    def _failure(self, error):
        text = redact(f"回放推理失败：{error}")
        with self._lock:
            if not self._state["error"]:
                self._state["error"] = text
            self._state["ready"] = False
        logging.getLogger("sport_vision.client").error(
            "录像测试模型负载异常：素材=%s\n%s",
            redact(self._state["video"]),
            exception_details(error),
        )

    def _candidates(self):
        if self._requested_video is not None:
            return [self._requested_video.resolve()]
        paths = []
        database = self.data_dir / "records.sqlite3"
        if database.is_file():
            try:
                with closing(
                    sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)
                ) as db:
                    paths = [
                        Path(row[0])
                        for row in db.execute(
                            "SELECT video_path FROM client_attempts "
                            "WHERE video_path IS NOT NULL AND video_error='' "
                            "AND finished_at IS NOT NULL AND started_at IS NOT NULL AND count>0 "
                            "ORDER BY finished_at DESC LIMIT 50"
                        )
                    ]
            except sqlite3.Error as error:
                logging.getLogger("sport_vision.client").warning(
                    "无法读取已有录像列表，改查录像目录：%s", redact(error)
                )
        # 独立配置或旧数据可能没有成绩库；这里只读历史文件，不创建或修改库。
        directory = self.data_dir / "attempts"
        if not paths and directory.is_dir():
            paths = sorted(
                directory.rglob("*.mp4"), key=lambda path: path.stat().st_mtime, reverse=True
            )
        return paths

    def _playlist(self):
        path = self._requested_video.resolve()
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            raise ValueError("无法读取推理素材清单，请选择有效的本地 JSON 清单。") from error
        if (
            not isinstance(data, dict)
            or not isinstance(data.get("videos"), list)
            or not isinstance(data.get("label", ""), str)
        ):
            raise ValueError("推理素材清单格式无效，请提供 videos 路径列表。")
        paths = []
        for value in data["videos"]:
            if not isinstance(value, str) or not value.strip():
                raise ValueError("推理素材清单只能包含本地录像文件路径。")
            value = value.strip()
            if "://" in value or value.lower().startswith(
                ("http:", "https:", "rtsp:", "rtsps:", "file:")
            ):
                raise ValueError("推理素材清单不支持网络地址，请使用本地录像文件。")
            item = Path(value).expanduser()
            paths.append((item if item.is_absolute() else path.parent / item).resolve())
        return redact(data.get("label") or path.stem), paths

    def _choose_videos(self):
        label, candidates = self._playlist() if self._is_playlist else ("", self._candidates())
        chosen = []
        for path in candidates:
            if self._stop.is_set():
                return []
            if not path.is_file():
                if self._requested_video is not None and not self._is_playlist:
                    raise ValueError("请选择存在的本地运动录像文件。")
                logging.getLogger("sport_vision.client").warning(
                    "跳过不存在的推理素材：%s", redact(path)
                )
                continue
            try:
                with self._services.open_video(str(path)) as source:
                    if not source.streams.video:
                        raise ValueError("录像没有视频轨道。")
                    frame = next(source.decode(video=0), None)
                    if frame is None:
                        raise ValueError("录像中没有可解码的画面。")
            except Exception as error:
                if self._requested_video is not None and not self._is_playlist:
                    raise ValueError("无法读取所选推理素材，请选择完整的本地录像。") from error
                logging.getLogger("sport_vision.client").warning(
                    "跳过不可用的推理素材：%s\n%s", redact(path), exception_details(error)
                )
                continue
            chosen.append(path.resolve())
            if not self._is_playlist:
                break
        if not chosen:
            raise ValueError("没有可用的运动录像，请先选择已有实拍录像或有效的推理素材清单。")
        with self._lock:
            self._state.update(
                playlist_label=label,
                videos=[redact(path) for path in chosen],
                video_count=len(chosen),
                video=redact(chosen[0]),
            )
        return chosen

    def _result(self, request_id):
        deadline = self._clock() + self.RESULT_TIMEOUT
        while not self._stop.is_set():
            result = self._worker.take_result()
            if result is not None:
                result.raise_for_error()
                generation = self._worker.stats["generation"]
                if result.generation == generation and result.request_id == request_id:
                    return result
            if self._clock() >= deadline:
                raise TimeoutError("回放姿态推理长时间没有返回结果，请检查模型和设备负载。")
            self._stop.wait(0.005)
        return None

    def _video_frames(self, path):
        try:
            with self._services.open_video(str(path)) as source:
                stream = source.streams.video[0]
                stream.codec_context.thread_count = 2
                rate = float(stream.average_rate or 25)
                rate = min(rate, self.MAX_FPS) if isfinite(rate) and rate > 0 else 25.0
                for frame in source.decode(video=0):
                    scale = min(1.0, 960 / max(frame.width, frame.height))
                    if scale < 1:
                        frame = frame.reformat(
                            width=max(1, round(frame.width * scale)),
                            height=max(1, round(frame.height * scale)),
                            format="bgr24",
                            interpolation="AREA",
                            threads=1,
                        )
                    yield frame.to_ndarray(format="bgr24"), rate
        except Exception as error:
            raise _VideoReadError("推理素材读取失败：" + redact(path)) from error

    def _play_video(self, path, timing):
        count = 0
        completed = False
        try:
            with closing(self._video_frames(path)) as frames:
                for image, rate in frames:
                    if self._stop.wait(max(0.0, timing["next_at"] - self._clock())):
                        break
                    timing["timestamp_ms"] = max(
                        timing["timestamp_ms"] + 1,
                        round((self._clock() - timing["origin"]) * 1000),
                    )
                    request = self._worker.submit(image, timing["timestamp_ms"])
                    result = self._result(request)
                    if result is None:
                        break
                    now = self._clock()
                    self._rate.record(now)
                    backend = self._worker.stats.get("backend", {})
                    with self._lock:
                        if now - self._preview_at >= 0.2:
                            self._preview = (result.frame, result.poses)
                            self._preview_at = now
                        self._state.update(
                            frames=self._state["frames"] + 1,
                            detected_frames=self._state["detected_frames"] + bool(result.poses),
                            ready=True,
                            backend=redact(backend.get("provider", "")),
                            device=redact(backend.get("device", "")),
                        )
                    count += 1
                    timing["next_at"] = max(timing["next_at"] + 1 / rate, now)
                else:
                    completed = True
        except _VideoReadError as error:
            if not self._is_playlist:
                raise
            logging.getLogger("sport_vision.client").warning(
                "跳过读取中断的推理素材：%s\n%s", redact(path), exception_details(error)
            )
        return count, completed

    def _run(self):
        try:
            paths = self._choose_videos()
            if not paths or self._stop.is_set():
                return
            if not Path(self._services.model).is_file():
                raise ValueError("缺少人体识别模型，请先按安装说明准备模型。")
            self._worker = self._services.worker_factory(
                self._services.model, situp_candidates=True, _max_side=960
            )
            self._worker.__enter__()
            origin = self._clock()
            timing = {"origin": origin, "next_at": origin, "timestamp_ms": -1}
            while not self._stop.is_set():
                count = 0
                for index, path in enumerate(paths, 1):
                    if self._stop.is_set():
                        break
                    with self._lock:
                        self._state.update(video=redact(path), video_index=index)
                    logging.getLogger("sport_vision.client").info(
                        "录像测试推理素材：第 %s/%s 段；素材=%s", index, len(paths), redact(path)
                    )
                    frames, completed = self._play_video(path, timing)
                    count += frames
                    if completed:
                        with self._lock:
                            self._state["clips_completed"] += 1
                if not self._stop.is_set():
                    if not count:
                        raise ValueError("推理素材没有可用画面。")
                    with self._lock:
                        self._state["loops"] += 1
        except Exception as error:
            if not self._stop.is_set():
                self._failure(error)
        finally:
            if self._worker is not None:
                try:
                    self._worker.close()
                except Exception as error:
                    self._failure(error)
            with self._lock:
                self._state["running"] = False
