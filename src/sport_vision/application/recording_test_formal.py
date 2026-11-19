"""实时素材驱动正式单人流程，自动开测、保存和下一轮。"""

from dataclasses import dataclass, replace
import logging
from pathlib import Path
from threading import Event, Lock, Thread
from time import monotonic
from typing import Callable

from sport_vision.application.controller import ControllerServices, StationController
from sport_vision.application.recording_test_load import ReplayInferenceLoad
from sport_vision.common.diagnostics import exception_details, redact
from sport_vision.common.frame_rate import FrameRate
from sport_vision.media.stream_recording import camera_recording
from sport_vision.storage.client_records import ClientRecords


def _feed_factory(**kwargs):
    from sport_vision.camera.playlist_feed import VideoPlaylistFeed

    return VideoPlaylistFeed(**kwargs)


@dataclass
class FormalPressureServices:
    """保留正式业务实现，仅替换设备、时钟与记录存储边界。"""

    clock: Callable = monotonic
    feed_factory: Callable = _feed_factory
    controller_services: ControllerServices | None = None
    records_factory: Callable = ClientRecords


class _PressureStation(StationController):
    def _initialize(self):
        # 父客户端持有全局实例锁和日志；本轮只持有独立压力测试成绩库。
        self._records = self._services.records(self.data_dir / "records.sqlite3")


class _CameraRoundRecording:
    """每轮保存真实摄像头，素材识别事件不冒充摄像头的源时间戳。"""

    def __init__(self, recorder, camera_provider):
        self._recorder = recorder
        self._camera_provider = camera_provider
        self._error = ""
        self._last_sample = None

    def __getattr__(self, name):
        return getattr(self._recorder, name)

    @property
    def error(self):
        return self._error or self._recorder.error

    def note(self, captured_at, lines, *, frame=None, **fields):
        for key in ("source_pts", "time_base", "stream_id"):
            fields.pop(key, None)
        self._recorder.note(
            captured_at,
            lines,
            inference_source="playlist",
            frame=None,
            **fields,
        )

    def write(self, frame, captured_at, label="situps"):
        camera = self._camera_provider()
        latest = camera.latest if camera is not None else None
        if latest is None:
            self._error = "实时摄像头没有可录制的画面。"
            return
        if latest is not self._last_sample:
            self._recorder.write(latest[1], latest[0], label)
            self._last_sample = latest

    def set_fps(self, fps):
        camera = self._camera_provider()
        if camera is not None:
            self._recorder.set_fps(camera.fps)


class FormalPressureLoad:
    """素材输入独立实时推进；正式控制器自行处理排队、计数与生命周期。"""

    STOP_SECONDS = 5.0

    def __init__(
        self,
        video=None,
        *,
        data_dir: Path,
        output_dir: Path,
        camera_provider=None,
        camera_source=None,
        services=None,
    ):
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir) / "formal-flow"
        self._video = video
        self._camera_provider, self._camera_source = camera_provider, camera_source
        self._services = services or FormalPressureServices()
        self._clock = self._services.clock
        self._stop = Event()
        self._lock = Lock()
        self._thread = Thread(target=self._run, name="现场流程压力测试", daemon=True)
        self._started = False
        self._station = self._feed = None
        self._retained_worker = self._retained_recorder = None
        self._owned_workers, self._owned_recorders = [], []
        self._display_frame = None
        self._rate = FrameRate()
        self._worker_identity = None
        self._worker_counts = {}
        self._counted_attempts = set()
        self._state = dict(
            video="",
            videos=[],
            playlist_label="",
            video_count=0,
            video_index=0,
            loops=0,
            frames=0,
            fps=0.0,
            backend="",
            device="",
            error="",
            ready=False,
            running=False,
            rounds_started=0,
            rounds_completed=0,
            round_phase="idle",
            count=None,
            records_path=str(self.output_dir / "records.sqlite3"),
            submitted=0,
            skipped=0,
            input_frames=0,
            input_fps=0.0,
            round_video_mode="摄像头录像",
            round_recording_source="camera",
            inference_source="playlist",
            round_video_errors=0,
            round_recording_status="not_started",
            round_record_status="not_started",
            last_round_video_error="",
            last_round_recording_status="not_started",
            last_formal_error="",
        )

    @property
    def is_alive(self):
        feed_alive = self._feed is not None and self._feed.is_alive
        with self._lock:
            owners = [*self._owned_workers, *self._owned_recorders]
        return bool(self._thread.is_alive() or feed_alive or any(map(self._owner_alive, owners)))

    @staticmethod
    def _owner_alive(resource):
        thread = getattr(resource, "_thread", None)
        return thread is not None and thread.is_alive()

    def _own(self, resource, owners):
        with self._lock:
            # 已退出的录像对象不应连同缓冲帧保留到整夜结束。
            owners[:] = [owner for owner in owners if self._owner_alive(owner)]
            owners.append(resource)
        return resource

    def start(self):
        if self._started or self._stop.is_set():
            raise RuntimeError("现场流程压力测试已启动或关闭，请重新开始测试。")
        self._started = True
        with self._lock:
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
            state["videos"] = list(state["videos"])
        state["fps"] = round(self._rate.value(self._clock()), 2) if state["running"] else 0.0
        return state

    def take_display_frame(self):
        with self._lock:
            frame, self._display_frame = self._display_frame, None
        return frame

    def close(self):
        self._stop.set()
        if self._started and self._thread.ident is not None:
            self._thread.join(timeout=self.STOP_SECONDS)
        if self.is_alive:
            self._failure(RuntimeError("现场流程压力测试仍在保存或退出，请等待清理完成。"))

    def _failure(self, error):
        with self._lock:
            self._state["error"] = self._state["error"] or redact(error)
            self._state["ready"] = False
        logging.getLogger("sport_vision.client").error(
            "现场流程压力测试异常\n%s", exception_details(error)
        )

    def _record_camera(self, directory, **kwargs):
        camera = self._camera_provider() if self._camera_provider is not None else None
        if camera is None:
            raise OSError("实时摄像头尚未连接，本轮无法保存摄像头录像。")
        recorder = camera_recording(directory, source=self._camera_source, camera=camera)
        with self._lock:
            self._state["round_video_mode"] = (
                "摄像头原码流" if getattr(recorder, "raw_stream", False) else "摄像头画面录像"
            )
        return _CameraRoundRecording(recorder, self._camera_provider)

    def _event(self, kind, value):
        if kind == "frame":
            with self._lock:
                self._display_frame = value
        elif kind == "saved":
            attempt_id = value["attempt_id"]
            if attempt_id not in self._counted_attempts:
                self._counted_attempts.add(attempt_id)
                with self._lock:
                    self._state["rounds_completed"] += 1
                    self._state["round_video_errors"] += bool(value.get("video_error"))
                    self._state["last_round_video_error"] = redact(value.get("video_error", ""))
                    self._state["last_round_recording_status"] = (
                        "failed" if value.get("video_error") else "saved"
                    )
                    self._state["last_round_count"] = value.get("count")
                    self._state["last_round_video"] = str(value.get("video_path") or "")
        elif kind == "error":
            # 就位等业务提示不会切断计时；失败状态由正式结果和下一轮门槛判断。
            with self._lock:
                self._state["last_formal_error"] = redact(value)
            logging.getLogger("sport_vision.client").warning(
                "现场流程压力测试提示：%s", redact(value)
            )

    def _open(self):
        selector = ReplayInferenceLoad(self._video, data_dir=self.data_dir)
        paths = selector._choose_videos()
        if not paths or self._stop.is_set():
            return
        selection = selector.poll()
        with self._lock:
            for key in ("video", "videos", "playlist_label", "video_count"):
                self._state[key] = selection[key]
        self._feed = self._services.feed_factory(playlist=paths, clock=self._clock)
        injected = self._services.controller_services
        base = injected or ControllerServices()
        recorder_factory = injected.recorder if injected is not None else self._record_camera
        options = replace(
            base,
            clock=self._clock,
            feed=lambda *args, **kwargs: self._feed,
            records=self._services.records_factory,
            situp_worker=lambda *args, **kwargs: self._own(
                base.situp_worker(*args, **kwargs),
                self._owned_workers,
            ),
            recorder=lambda *args, **kwargs: self._own(
                recorder_factory(*args, **kwargs),
                self._owned_recorders,
            ),
        )
        self._station = _PressureStation(
            self._event, self.output_dir, services=options, start_thread=False
        )
        self._station._initialize()
        self._station._initialized = True
        self._station._dispatch("connect", {"source": 0, "device_name": "压力测试素材回放"})

    def _collect(self):
        station = self._station
        worker = station._worker
        stats = worker.stats if worker is not None else {}
        if worker is not self._worker_identity:
            self._worker_identity, self._worker_counts = worker, {}
        deltas = {
            key: max(0, stats.get(key, 0) - self._worker_counts.get(key, 0))
            for key in ("completed", "submitted", "skipped")
        }
        self._worker_counts = dict(stats)
        for _ in range(deltas["completed"]):
            self._rate.record(self._clock())
        source = self._feed.stats
        backend = stats.get("backend", {})
        values = station._session_values()
        with self._lock:
            self._state["frames"] += deltas["completed"]
            self._state["submitted"] += deltas["submitted"]
            self._state["skipped"] += deltas["skipped"]
            self._state.update(
                video=redact(source.get("video", self._state["video"])),
                video_index=source.get("video_index", 0),
                loops=source.get("loops", 0),
                input_frames=source.get("source_frames", 0),
                input_emitted=source.get("source_emitted", 0),
                input_skipped=source.get("source_skipped", 0),
                input_fps=self._feed.receive_fps,
                source_fps=source.get("source_fps", 0),
                backend=redact(backend.get("provider", self._state["backend"])),
                device=redact(backend.get("device", self._state["device"])),
                ready=station._model_ready,
                round_phase=values["phase"],
                count=values["count"],
                round_elapsed=values["elapsed"],
                record_status=station._record_status,
                round_record_status=station._record_status,
                round_recording_status=station._recording_status,
                current_attempt_id=(station._attempt or {}).get("attempt_id"),
                current_video=str(getattr(station._recorder, "last_path", None) or ""),
            )

    def _tick(self):
        station = self._station
        if station is None:
            return
        if self._feed.error:
            raise RuntimeError("实时素材输入中断：" + redact(self._feed.error))
        station._tick()
        self._collect()
        if station._record_status == "failed":
            raise RuntimeError("压力测试记录保存失败，已停止自动换轮，请检查磁盘。")
        if station._worker is None:
            with self._lock:
                reason = self._state["last_formal_error"]
            raise RuntimeError(
                "正式姿态识别进程已退出：" + reason
                if reason
                else "正式姿态识别进程已退出，请检查错误日志。"
            )
        if station._can_next():
            if any(map(self._owner_alive, self._owned_recorders)):
                raise RuntimeError("本轮录像后台尚未退出，已停止自动换轮，请检查磁盘和录像日志。")
            station._dispatch("next", {})
            self._collect()
        if station._attempt is None and station._model_ready and not self._stop.is_set():
            number = self._state["rounds_started"] + 1
            station._dispatch(
                "prepare",
                {
                    "student_id": f"压力测试-{number:06d}",
                    "student_name": "自动循环压力测试",
                    "speech_enabled": False,
                    "recording_enabled": True,
                    "recording_dir": str(self.output_dir / "camera-rounds"),
                },
            )
            station._session.start_allowed = False
            now = self._clock()
            station._session.start_synchronised(
                max(station._session._prep_until, now + 0.001),
                now,
                require_ready=False,
            )
            with self._lock:
                self._state["rounds_started"] += 1
            self._collect()

    def _shutdown(self):
        station = self._station
        if station is None:
            return
        try:
            self._retained_worker, self._retained_recorder = station._worker, station._recorder
            if station._active:
                station._stop()
                deadline = monotonic() + 2.0
                pause = Event()
                while station._active and monotonic() < deadline:
                    station._tick()
                    self._collect()
                    pause.wait(0.01)
                if station._active:
                    station._finish("early_stop", "压力测试已停止")
            if station._record_status == "failed":
                raise RuntimeError("停止时压力测试记录尚未保存，请检查压力测试记录库。")
            self._collect()
        finally:
            station._dispose()

    def _run(self):
        try:
            self._open()
            while not self._stop.is_set():
                self._tick()
                self._stop.wait(0.01)
        except Exception as error:
            self._failure(error)
        finally:
            try:
                self._shutdown()
            except Exception as error:
                self._failure(error)
            with self._lock:
                self._state["running"] = False
                self._state["ready"] = False
