"""Run stateful pull-up vision in one isolated, latest-frame worker."""

from dataclasses import asdict, dataclass, replace
import json
from multiprocessing.shared_memory import SharedMemory

import numpy as np

from sport_vision.vision.pose_worker import PoseWorker, QueuedPoseWorker


@dataclass(frozen=True)
class BarSnapshot:
    line: object = None
    frame_shape: object = None
    failed: bool = False
    issue: str = ""
    region: tuple[float, float, float, float] | None = None


@dataclass(frozen=True)
class PullUpSnapshot:
    bar: BarSnapshot = BarSnapshot()
    chin: object = None
    landmarks: object = None


@dataclass(frozen=True)
class PullUpAnalysis:
    observation: object
    snapshot: PullUpSnapshot


@dataclass(frozen=True)
class _PullUpRequest:
    frame: object
    now: float
    running: bool
    calibration: object


@dataclass(frozen=True)
class _SharedFrame:
    name: str
    shape: tuple[int, ...]


def _observe_request(vision, request, timestamp_ms):
    source = request.frame
    if not isinstance(source, _SharedFrame):
        return vision.observe(source, timestamp_ms, request.now, running=request.running)
    shared = SharedMemory(name=source.name)
    frame = np.ndarray(source.shape, dtype=np.uint8, buffer=shared.buf)
    frame.flags.writeable = False
    try:
        return vision.observe(frame, timestamp_ms, request.now, running=request.running)
    finally:
        del frame
        shared.close()


def _pullup_process(connection, model, num_poses):
    """The child alone owns mutable tracking/calibration and native models."""
    try:
        import cv2

        from sport_vision.exercises.pullup_session import PullUpConfig
        from sport_vision.vision.pullup_vision import PullUpVision

        cv2.setNumThreads(1)
        options = json.loads(model)
        config = PullUpConfig(**options["config"])
        with PullUpVision(
            options["pose_model"],
            options["face_model"],
            config,
            prefer_gpu=options["prefer_gpu"],
        ) as vision:
            connection.send(("ready", vision.backend))
            while True:
                kind, request_id, request, timestamp_ms = connection.recv()
                if kind != "infer":
                    raise ValueError("引体向上识别请求无效。")
                if request.calibration is not None:
                    line, reference, region = request.calibration
                    vision.set_bar(line, reference, region=region)
                observation = _observe_request(vision, request, timestamp_ms)
                snapshot = PullUpSnapshot(
                    BarSnapshot(
                        vision.bar.line,
                        vision.bar.frame_shape,
                        vision.bar.failed,
                        vision.bar.issue,
                        vision.bar.region,
                    ),
                    tuple(vision.chin) if vision.chin is not None else None,
                    tuple(vision.landmarks) if vision.landmarks is not None else None,
                )
                connection.send(("result", request_id, PullUpAnalysis(observation, snapshot)))
    except (EOFError, BrokenPipeError):
        pass
    except BaseException as error:
        try:
            connection.send(("error", f"{type(error).__name__}: {error}"[:1000]))
        except (EOFError, OSError):
            pass
    finally:
        connection.close()


class _PullUpModelWorker(PoseWorker):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, _resize_input=False, **kwargs)
        self._calibration_sent = False
        self._shared = None

    def _wire_payload(self, request):
        # Readiness was checked before building the payload. A rebuilt child
        # always gets the reference, even if the previous child had it.
        if self._calibration_sent:
            request = replace(request, calibration=None)
        frame = request.frame
        if frame.dtype != np.uint8 or frame.nbytes < 1024 * 1024:
            return request
        if self._shared is None or self._shared.size != frame.nbytes:
            self._release_shared()
            try:
                self._shared = SharedMemory(create=True, size=frame.nbytes)
            except OSError:
                return request
        # The queue permits one in-flight request. The child releases its view
        # before it returns a result, so the next request can reuse this slot.
        np.copyto(np.ndarray(frame.shape, dtype=np.uint8, buffer=self._shared.buf), frame)
        return replace(request, frame=_SharedFrame(self._shared.name, frame.shape))

    def _release_shared(self):
        shared, self._shared = self._shared, None
        if shared is not None:
            try:
                shared.close()
            finally:
                shared.unlink()

    def infer(self, request, timestamp_ms, poll=None):
        result = super().infer(request, timestamp_ms, poll=poll)
        self._calibration_sent = True
        return result

    def close(self):
        self._calibration_sent = False
        try:
            super().close()
        finally:
            self._release_shared()


class QueuedPullUpVision:
    """Expose only complete snapshots to the UI; reset by generation."""

    def __init__(
        self,
        pose_model,
        face_model,
        config,
        *,
        prefer_gpu=None,
        _target=None,
        _ready_timeout=15.0,
        _infer_timeout=1.5,
    ):
        spec = json.dumps(
            dict(
                pose_model=str(pose_model),
                face_model=str(face_model),
                config=asdict(config),
                prefer_gpu=prefer_gpu,
            )
        )
        worker = _PullUpModelWorker(
            spec,
            _target=_target or _pullup_process,
            _ready_timeout=_ready_timeout,
            _infer_timeout=_infer_timeout,
        )
        self._queue = QueuedPoseWorker(_worker=worker)
        self._snapshot = PullUpSnapshot()
        self._calibration = None

    def __enter__(self):
        self._queue.__enter__()
        return self

    def __exit__(self, *exc):
        self.close()

    @property
    def bar(self):
        return self._snapshot.bar

    @property
    def chin(self):
        return self._snapshot.chin

    @property
    def landmarks(self):
        return self._snapshot.landmarks

    @property
    def stats(self):
        return self._queue.stats

    def set_bar(self, line, frame, *, region=None):
        from sport_vision.vision.pullup_vision import validate_test_region

        line = line.validate(frame)
        region = validate_test_region(region, frame, line) if region is not None else None
        self._queue.flush()
        self._calibration = (line, frame.copy(), region)
        self._snapshot = PullUpSnapshot(BarSnapshot(line, frame.shape[:2], region=region))

    def reset(self):
        self._queue.flush()
        self._snapshot = PullUpSnapshot(self.bar)

    def invalidate(self, issue):
        self._queue.flush()
        self._snapshot = PullUpSnapshot(replace(self.bar, failed=True, issue=issue))

    def submit(self, frame, timestamp_ms, now, *, running=False, metadata=None):
        if self._calibration is None or self.bar.failed:
            return None
        request = _PullUpRequest(frame, now, running, self._calibration)
        return self._queue.submit(request, timestamp_ms, metadata)

    def take_result(self):
        result = self._queue.take_result()
        if result is None:
            return None
        # Preserve the generic result API, with the true camera image attached.
        result = replace(result, frame=result.frame.frame)
        if result.error is None:
            self._snapshot = result.poses.snapshot
        return result

    def pending_before(self, timestamp_ms):
        return self._queue.pending_before(timestamp_ms)

    def close(self):
        self._queue.close()
