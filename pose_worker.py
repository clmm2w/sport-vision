"""Keep pose model initialization and inference outside the GUI process."""

from math import isfinite
import multiprocessing
from pathlib import Path
from threading import Event, Lock, Thread
from time import monotonic


class PoseWorkerError(RuntimeError):
    """The pose process could not supply a usable result within its budget."""


class InferenceCancelled(RuntimeError):
    """A GUI poll callback requested an immediate operator stop."""

    def __init__(self, key):
        self.key = key
        super().__init__("Pose inference cancelled by the operator.")


def _model_process(connection, model, num_poses):
    """Spawn target; imports stay here so GUI modules can use PoseWorker."""
    try:
        from situp_demo import create_detector, detect_poses

        with create_detector(Path(model), num_poses=num_poses) as detector:
            connection.send(("ready", None))
            while True:
                packet = connection.recv()
                kind, request_id, frame, timestamp_ms = packet
                if kind != "infer":
                    raise ValueError("Unexpected pose request")
                poses = detect_poses(detector, frame, timestamp_ms)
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

    POLL_SECONDS = 0.02
    STOP_SECONDS = 0.2

    def __init__(self, model, num_poses=4, *, _target=None,
                 _ready_timeout=5.0, _infer_timeout=0.75):
        if type(num_poses) is not int or num_poses <= 0:
            raise ValueError("The number of poses must be a positive integer.")
        if any(not isfinite(value) or value <= 0 for value in (_ready_timeout, _infer_timeout)):
            raise ValueError("Pose process timeouts must be positive and finite.")
        self.model = str(model)
        self.num_poses = num_poses
        self._target = _target or _model_process
        self._ready_timeout = _ready_timeout
        self._infer_timeout = _infer_timeout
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
                raise PoseWorkerError(f"Could not send the camera frame: {send_errors[0]}")
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise PoseWorkerError(f"Pose {stage} timed out. Check device load and retry the test.")
            try:
                if self._connection.poll(min(self.POLL_SECONDS, remaining)):
                    return self._connection.recv()
            except (EOFError, OSError) as error:
                code = self._process.exitcode
                raise PoseWorkerError(f"Pose process disconnected during {stage} (exit code {code}).") from error
            if not self._process.is_alive():
                raise PoseWorkerError(
                    f"Pose process exited during {stage} (exit code {self._process.exitcode})."
                )

    def _ensure_ready(self, poll):
        if self._ready and self._process is not None and self._process.is_alive():
            return
        self.close()
        if self._process is not None:
            raise PoseWorkerError("The previous pose process could not be stopped. Restart this station.")
        parent, child = self._context.Pipe()
        self._connection = parent
        self._process = self._context.Process(
            target=self._target, args=(child, self.model, self.num_poses), daemon=True,
        )
        try:
            self._process.start()
        except (OSError, RuntimeError, ValueError) as error:
            raise PoseWorkerError(f"Could not start the pose process: {error}") from error
        finally:
            child.close()
        packet = self._receive(monotonic() + self._ready_timeout, poll, "initialization")
        if not isinstance(packet, tuple) or not packet:
            raise PoseWorkerError("Pose process returned an invalid initialization response.")
        if packet[0] == "error" and len(packet) == 2:
            raise PoseWorkerError(f"Pose initialization failed: {packet[1]}")
        if packet != ("ready", None):
            raise PoseWorkerError("Pose process did not confirm model initialization.")
        self._ready = True

    def infer(self, frame, timestamp_ms, poll=None):
        if not self._in_flight.acquire(blocking=False):
            raise PoseWorkerError("Another pose frame is already being processed.")
        try:
            self._ensure_ready(poll)
            self._request_id += 1
            request_id = self._request_id
            send_done = Event()
            send_errors = []
            connection = self._connection

            def send_frame():
                try:
                    connection.send(("infer", request_id, frame, timestamp_ms))
                except Exception as error:
                    send_errors.append(str(error))
                finally:
                    send_done.set()

            self._sender = Thread(target=send_frame, daemon=True)
            self._sender.start()
            packet = self._receive(monotonic() + self._infer_timeout, poll, "inference",
                                   send_done, send_errors)
            self._sender.join(timeout=self.STOP_SECONDS)
            if not self._sender.is_alive():
                self._sender = None
            if not isinstance(packet, tuple) or not packet:
                raise PoseWorkerError("Pose process returned an invalid inference response.")
            if packet[0] == "error" and len(packet) == 2:
                raise PoseWorkerError(f"Pose inference failed: {packet[1]}")
            if len(packet) != 3 or packet[0] != "result" or packet[1] != request_id:
                raise PoseWorkerError("Pose process returned a result for the wrong frame.")
            return packet[2]
        except BaseException:
            self.close()
            raise
        finally:
            self._in_flight.release()
