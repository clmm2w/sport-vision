"""Keep pose model initialization and inference outside the GUI process."""

from math import isfinite
import multiprocessing
from dataclasses import dataclass
from pathlib import Path
from threading import Condition, Event, Lock, Thread
from time import monotonic


class PoseWorkerError(RuntimeError):
    """The pose process could not supply a usable result within its budget."""


class InferenceCancelled(RuntimeError):
    """A GUI poll callback requested an immediate operator stop."""

    def __init__(self, key):
        self.key = key
        super().__init__("操作员已取消姿态识别。")


def _model_process(connection, model, num_poses, *, situp_candidates=False):
    """Spawn target; imports stay here so GUI modules can use PoseWorker."""
    try:
        import cv2

        cv2.setNumThreads(1)
        prefer_gpu = num_poses == 1 or situp_candidates
        if prefer_gpu:
            from sport_vision.vision.single_pose import SinglePoseDetector

            context = SinglePoseDetector(Path(model), num_poses=num_poses)
        else:
            from sport_vision.vision.pose import create_detector, detect_poses

            context = create_detector(Path(model), num_poses=num_poses)
        with context as detector:
            connection.send(
                (
                    "ready",
                    detector.backend
                    if prefer_gpu
                    else dict(provider="CPUExecutionProvider", device="CPU"),
                )
            )
            while True:
                packet = connection.recv()
                kind, request_id, frame, timestamp_ms = packet
                if kind != "infer":
                    raise ValueError("姿态识别请求无效")
                poses = (
                    detector.detect(frame, timestamp_ms)
                    if prefer_gpu
                    else detect_poses(detector, frame, timestamp_ms)
                )
                connection.send(("result", request_id, poses))
    except (EOFError, BrokenPipeError):
        pass
    except BaseException as error:
        try:
            connection.send(("error", f"{type(error).__name__}: {error}"[:1000]))
        except (EOFError, OSError):
            pass
    finally:
        connection.close()


class PoseWorker:
    """One in-flight request with bounded process cleanup and GUI polling.

    Startup is lazy so the first infer() can keep pumping the GUI during the
    separate model initialization budget. A failed request destroys its worker;
    the next infer() starts a fresh one for an operator-requested retest.
    """

    POLL_SECONDS = 0.005
    STOP_SECONDS = 0.2

    def __init__(
        self,
        model,
        num_poses=4,
        *,
        situp_candidates=False,
        _target=None,
        _ready_timeout=None,
        _infer_timeout=0.75,
        _resize_input=True,
        _max_side=1280,
    ):
        if type(num_poses) is not int or num_poses <= 0:
            raise ValueError("人体识别数量必须为正整数。")
        _ready_timeout = (
            (15.0 if num_poses == 1 or situp_candidates else 5.0)
            if _ready_timeout is None
            else _ready_timeout
        )
        if any(
            not isfinite(value) or value <= 0
            for value in (_ready_timeout, _infer_timeout, _max_side)
        ):
            raise ValueError("姿态识别进程超时时间必须为有限正数。")
        self.model = str(model)
        self.num_poses = num_poses
        self._target = _target or _model_process
        self._target_options = (
            {"situp_candidates": True} if situp_candidates and not _target else {}
        )
        self._ready_timeout = _ready_timeout
        self._infer_timeout = _infer_timeout
        self._resize_input = _resize_input
        self._max_side = _max_side
        self.backend = dict(provider="CPUExecutionProvider", device="CPU", fallback_reason="")
        self._context = multiprocessing.get_context("spawn")
        self._process = None
        self._connection = None
        self._ready = False
        self._sender = None
        self._request_id = 0
        self._in_flight = Lock()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        """Terminate even a stuck native model call, without an unbounded join."""
        process = self._process
        self._ready = False
        if process is not None:
            if process.is_alive():
                process.terminate()
                process.join(timeout=self.STOP_SECONDS)
            if process.is_alive():
                process.kill()
                process.join(timeout=self.STOP_SECONDS)
        sender = self._sender
        if sender is not None:
            if sender.ident is not None:
                sender.join(timeout=self.STOP_SECONDS)
            if sender.ident is None or not sender.is_alive():
                self._sender = None
        if self._connection is not None:
            self._connection.close()
            self._connection = None
        if process is not None and not process.is_alive():
            if process.pid is not None:
                process.join(timeout=0)
            process.close()
            self._process = None

    def _receive(self, deadline, poll, stage, send_done=None, send_errors=None):
        while True:
            if poll is not None:
                poll()
            if send_done is not None and send_done.is_set() and send_errors:
                raise PoseWorkerError(f"无法发送摄像头画面：{send_errors[0]}")
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise PoseWorkerError(f"姿态识别{stage}超时，请检查设备负载后重测。")
            try:
                if self._connection.poll(min(self.POLL_SECONDS, remaining)):
                    return self._connection.recv()
            except (EOFError, OSError) as error:
                code = self._process.exitcode
                raise PoseWorkerError(f"姿态识别进程在{stage}时断开（退出码：{code}）。") from error
            if not self._process.is_alive():
                raise PoseWorkerError(
                    f"姿态识别进程在{stage}时退出（退出码：{self._process.exitcode}）。"
                )

    def _ensure_ready(self, poll):
        if self._ready and self._process is not None and self._process.is_alive():
            return
        self.close()
        if self._process is not None:
            raise PoseWorkerError("无法停止上一轮姿态识别进程，请重启当前机位。")
        parent, child = self._context.Pipe()
        self._connection = parent
        self._process = self._context.Process(
            target=self._target,
            args=(child, self.model, self.num_poses),
            kwargs=self._target_options,
            daemon=True,
        )
        try:
            self._process.start()
        except (OSError, RuntimeError, ValueError) as error:
            raise PoseWorkerError(f"无法启动姿态识别进程：{error}") from error
        finally:
            child.close()
        packet = self._receive(monotonic() + self._ready_timeout, poll, "初始化")
        if not isinstance(packet, tuple) or not packet:
            raise PoseWorkerError("姿态识别进程返回了无效的初始化响应。")
        if packet[0] == "error" and len(packet) == 2:
            raise PoseWorkerError(f"姿态识别初始化失败：{packet[1]}")
        if (
            len(packet) != 2
            or packet[0] != "ready"
            or (packet[1] is not None and not isinstance(packet[1], dict))
        ):
            raise PoseWorkerError("姿态识别进程未确认模型初始化完成。")
        if isinstance(packet[1], dict):
            self.backend = dict(packet[1])
        self._ready = True

    def _wire_payload(self, frame):
        return frame

    def infer(self, frame, timestamp_ms, poll=None):
        if not self._in_flight.acquire(blocking=False):
            raise PoseWorkerError("已有另一帧画面正在进行姿态识别。")
        try:
            self._ensure_ready(poll)
            self._request_id += 1
            request_id = self._request_id
            send_done = Event()
            send_errors = []
            connection = self._connection
            inference_frame = frame
            if self._resize_input:
                height, width = frame.shape[:2]
                if max(height, width) > self._max_side:
                    import cv2

                    scale = self._max_side / max(height, width)
                    inference_frame = cv2.resize(
                        frame,
                        (round(width * scale), round(height * scale)),
                        interpolation=cv2.INTER_AREA,
                    )
            payload = self._wire_payload(inference_frame)

            def send_frame():
                try:
                    connection.send(("infer", request_id, payload, timestamp_ms))
                except Exception as error:
                    send_errors.append(str(error))
                finally:
                    send_done.set()

            self._sender = Thread(target=send_frame, daemon=True)
            self._sender.start()
            packet = self._receive(
                monotonic() + self._infer_timeout, poll, "推理", send_done, send_errors
            )
            self._sender.join(timeout=self.STOP_SECONDS)
            if not self._sender.is_alive():
                self._sender = None
            if not isinstance(packet, tuple) or not packet:
                raise PoseWorkerError("姿态识别进程返回了无效的识别响应。")
            if packet[0] == "error" and len(packet) == 2:
                raise PoseWorkerError(f"姿态识别失败：{packet[1]}")
            if len(packet) != 3 or packet[0] != "result" or packet[1] != request_id:
                raise PoseWorkerError("姿态识别进程返回的结果与请求画面不符。")
            poses = packet[2]
            if inference_frame is not frame:
                from sport_vision.exercises.situp_counter import Landmark

                scale_x = width / inference_frame.shape[1]
                scale_y = height / inference_frame.shape[0]
                poses = [
                    [
                        Landmark(point.x * scale_x, point.y * scale_y, point.visibility)
                        for point in pose
                    ]
                    for pose in poses
                ]
            return poses
        except BaseException:
            self.close()
            raise
        finally:
            self._in_flight.release()


@dataclass(frozen=True)
class PoseResult:
    """A result belongs to its submitted frame, never to the newest preview."""

    request_id: int
    generation: int
    frame: object
    timestamp_ms: int
    metadata: object
    poses: object
    error: object
    submitted_at: float
    started_at: float
    finished_at: float

    def raise_for_error(self):
        if self.error is not None:
            raise self.error


@dataclass(frozen=True)
class _PoseRequest:
    request_id: int
    generation: int
    model_generation: int
    frame: object
    timestamp_ms: int
    metadata: object
    submitted_at: float


class _QueueCancelled(RuntimeError):
    """Internal signal: only the inference thread closes the model worker."""


class QueuedPoseWorker:
    """Keep one active inference and at most one newest pending frame.

    submit()/take_result() never wait for the model. A completed result stays
    available until consumed; the thread pauses before starting another model
    call so a slow GUI cannot silently discard completed scoring results.
    Frames and metadata are retained by reference and must not be mutated by
    the submitter. In particular, callers draw overlays on a separate image.
    flush() cancels the old generation, including an active call, and lets the
    next generation start with a fresh model process and timestamp history.
    flush(reset_model=False) only discards old results and keeps the process;
    callers must keep timestamps increasing and reset their own exercise state.
    """

    STOP_SECONDS = 1.5

    def __init__(self, model=None, num_poses=4, *, _worker=None, **worker_options):
        self._worker = (
            _worker
            if _worker is not None
            else PoseWorker(model, num_poses=num_poses, **worker_options)
        )
        self._condition = Condition()
        self._thread = Thread(target=self._run, name="姿态识别队列", daemon=True)
        self._started = False
        self._closed = False
        self._generation = 0
        self._model_generation = 0
        self._request_id = 0
        self._pending = None
        self._active = None
        self._result = None
        self._counts = dict(submitted=0, completed=0, skipped=0, stale=0, errors=0)

    def __enter__(self):
        with self._condition:
            self._start_locked()
        return self

    def __exit__(self, *exc):
        self.close()

    def _start_locked(self):
        if self._closed:
            raise PoseWorkerError("姿态识别队列已关闭，无法继续提交画面。")
        if not self._started:
            try:
                self._thread.start()
            except (OSError, RuntimeError) as error:
                raise PoseWorkerError(f"无法启动姿态识别队列：{error}") from error
            self._started = True

    def submit(self, frame, timestamp_ms, metadata=None):
        """Accept a frame and return its id; replace only waiting work."""
        with self._condition:
            self._start_locked()
            self._request_id += 1
            request = _PoseRequest(
                self._request_id,
                self._generation,
                self._model_generation,
                frame,
                timestamp_ms,
                metadata,
                monotonic(),
            )
            if self._pending is not None:
                self._counts["skipped"] += 1
            self._pending = request
            self._counts["submitted"] += 1
            self._condition.notify_all()
            return request.request_id

    def take_result(self):
        """Return one original-frame result, or None, without waiting."""
        with self._condition:
            result, self._result = self._result, None
            if result is not None:
                self._condition.notify_all()
            return result

    def flush(self, *, reset_model=True):
        """丢弃旧轮次；仅在需要重置模型内部状态时取消推理并重建进程。"""
        with self._condition:
            self._generation += 1
            if reset_model:
                self._model_generation += 1
            if self._pending is not None:
                self._counts["skipped"] += 1
            self._pending = None
            self._result = None
            self._condition.notify_all()
            return self._generation

    def pending_before(self, timestamp_ms):
        """Whether accepted work/result at or before a cutoff still exists."""
        with self._condition:
            return any(
                item is not None
                and item.generation == self._generation
                and item.timestamp_ms <= timestamp_ms
                for item in (self._active, self._pending, self._result)
            )

    @property
    def stats(self):
        with self._condition:
            return dict(
                self._counts,
                generation=self._generation,
                in_flight=self._active is not None,
                pending=self._pending is not None,
                result_ready=self._result is not None,
                in_flight_timestamp_ms=(self._active.timestamp_ms if self._active else None),
                pending_timestamp_ms=(self._pending.timestamp_ms if self._pending else None),
                result_timestamp_ms=(self._result.timestamp_ms if self._result else None),
                backend=dict(getattr(self._worker, "backend", {})),
            )

    def _poll(self, model_generation):
        with self._condition:
            if self._closed or model_generation != self._model_generation:
                raise _QueueCancelled()

    def _run(self):
        worker_generation = None
        try:
            while True:
                with self._condition:
                    self._condition.wait_for(
                        lambda: self._closed or (self._pending is not None and self._result is None)
                    )
                    if self._closed:
                        return
                    request, self._pending = self._pending, None
                    self._active = request
                started_at = monotonic()
                poses, error = None, None
                try:
                    if (
                        worker_generation is not None
                        and worker_generation != request.model_generation
                    ):
                        self._worker.close()
                    worker_generation = request.model_generation
                    self._poll(request.model_generation)
                    poses = self._worker.infer(
                        request.frame,
                        request.timestamp_ms,
                        poll=lambda: self._poll(request.model_generation),
                    )
                except _QueueCancelled:
                    # PoseWorker.infer already tears down a canceled process.
                    pass
                except Exception as caught:
                    error = (
                        caught
                        if isinstance(caught, PoseWorkerError)
                        else (PoseWorkerError(f"姿态识别后台处理失败：{caught}"))
                    )
                finished_at = monotonic()
                with self._condition:
                    self._active = None
                    if self._closed or request.generation != self._generation:
                        self._counts["stale"] += 1
                        continue
                    self._counts["errors" if error is not None else "completed"] += 1
                    self._result = PoseResult(
                        request.request_id,
                        request.generation,
                        request.frame,
                        request.timestamp_ms,
                        request.metadata,
                        poses,
                        error,
                        request.submitted_at,
                        started_at,
                        finished_at,
                    )
                    if error is not None and self._pending is not None:
                        # Do not restart failed inference behind an unread error.
                        self._pending = None
                        self._counts["skipped"] += 1
        finally:
            self._worker.close()

    def close(self):
        """Cancel through infer's poll callback and bound the thread join."""
        with self._condition:
            if not self._closed:
                self._closed = True
                self._generation += 1
                if self._pending is not None:
                    self._counts["skipped"] += 1
                self._pending = None
                self._result = None
                self._condition.notify_all()
            started = self._started
        if started:
            self._thread.join(timeout=self.STOP_SECONDS)
            if self._thread.is_alive():
                raise PoseWorkerError("姿态识别后台线程未能及时停止，请重启当前机位。")
        else:
            self._worker.close()
