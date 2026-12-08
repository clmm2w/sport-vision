"""与界面无关的单机位控制器；串行协调测试，采集和推理各有后台工作者。"""

from collections.abc import Callable
from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread
from time import monotonic
from typing import Any

from sport_vision.application.diagnostics import configure_logging, redact
from sport_vision.application.jump_rope_desktop import (
    COUNTDOWN_SECONDS,
    DRAIN_SECONDS,
    POST_CUTOFF_SECONDS,
    JumpRopeSession,
)
from sport_vision.application.situp_camera import CameraAttempt
from sport_vision.camera.camera_feed import CameraFeed
from sport_vision.camera.camera_frames import received_time, stream_identity
from sport_vision.camera.camera_source import resolve_camera_source
from sport_vision.common.diagnostics import exception_details
from sport_vision.common.overlay import draw_overlay
from sport_vision.common.paths import CLIENT_DIR, DEFAULT_FACE_MODEL, DEFAULT_MODEL
from sport_vision.common.frame_rate import FrameRate
from sport_vision.common.ui_text import EXERCISE_NAMES, status_name
from sport_vision.exercises.pullup_session import PullUpSession
from sport_vision.media.stream_recording import camera_recording
from sport_vision.speech.situp_speech import CameraSpeech, TestSpeech, situp_result_announcement
from sport_vision.speech.form_alerts import FormFeedback
from sport_vision.storage.client_records import ClientRecords
from sport_vision.vision.pose_worker import QueuedPoseWorker
from sport_vision.vision.pullup_vision import BarLine, validate_test_region
from sport_vision.vision.pullup_worker import QueuedPullUpVision


@dataclass
class ControllerServices:
    """可替换的设备边界，允许用假摄像头验证真实控制流程。"""

    clock: Callable[[], float] = monotonic
    feed: Callable[..., Any] = CameraFeed
    situp_worker: Callable[..., Any] = QueuedPoseWorker
    pullup_worker: Callable[..., Any] = QueuedPullUpVision
    records: Callable[..., Any] = ClientRecords
    recorder: Callable[..., Any] = camera_recording
    speaker: Callable[..., Any] = CameraSpeech
    jump_rope_worker: Callable[..., Any] = QueuedPoseWorker


class CommandRejected(ValueError):
    """操作不适用于当前阶段，不应因此中断正在进行的测试。"""


class StationController:
    """所有命令和业务状态只在控制线程修改，Qt 回调不得阻塞此线程。"""

    def __init__(
        self,
        on_event: Callable[[str, Any], None],
        data_dir: Path | None = None,
        *,
        services: ControllerServices | None = None,
        start_thread: bool = True,
        managed_records: ClientRecords | None = None,
    ) -> None:
        self.data_dir = Path(data_dir or CLIENT_DIR)
        self._emit = on_event
        self._services = services or ControllerServices()
        self._clock = self._services.clock
        self._commands: Queue[tuple[str, dict[str, Any]]] = Queue()
        self._wake = Event()
        self._thread = Thread(target=self._run, name="单机位测试控制", daemon=True)
        self._records = managed_records
        self._initialized = False
        self._managed = managed_records is not None
        self._synchronised = False
        self._group_start_at = None
        self._shared_started_at = None
        self._inference_rate = FrameRate()
        self._last_preview_at = float("-inf")
        self._last_observed_at = None
        self._logger = logging.getLogger("sport_vision.client")
        self._lock_file = None
        self._feed = self._worker = self._recorder = self._speaker = self._cues = None
        self._source = None
        self._device_name = self._device_key = ""
        self._exercise = "situp"
        self._phase = "idle"
        self._feedback = "请连接摄像头"
        self._model_ready = False
        self._latest = self._result_frame = None
        self._landmarks = None
        self._stream_id = None
        self._shape = None
        self._bar_line = self._test_region = None
        self._session = None
        self._attempt = None
        self._final_payload = None
        self._last_checkpoint = None
        self._last_checkpoint_at = 0.0
        self._record_status = self._recording_status = "not_started"
        self._recording_enabled = True
        self._origin = self._connected_at = self._clock()
        self._last_timestamp = -1
        self._last_submit = None
        self._stop_at = None
        self._closing = self._closed = False
        self._shutdown_at = None
        self._last_state_at = 0.0
        self._last_display = None
        self._form_feedback = FormFeedback()
        if start_thread:
            self._thread.start()

    def command(self, name: str, **kwargs: Any) -> None:
        """异步发送操作；不在调用者线程连接设备或写盘。"""
        if not self._closed:
            self._commands.put((name, kwargs))
            self._wake.set()

    def close(self) -> None:
        """请求后台保存和清理，完成时发送 closed 事件。"""
        self.command("shutdown")

    @property
    def is_alive(self) -> bool:
        return self._thread.is_alive()

    def _initialize(self) -> None:
        if self._managed:
            # The containing application owns recovery, logging and the
            # exclusive runtime lock. Child stations must not recover each other.
            return
        self.data_dir.mkdir(parents=True, exist_ok=True)
        lock = (self.data_dir / ".client.lock").open("a+b")
        try:
            if os.name == "nt":
                import msvcrt

                lock.seek(0)
                if lock.read(1) == b"":
                    lock.write(b"0")
                    lock.flush()
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            lock.close()
            raise RuntimeError("这个数据目录已有客户端运行，请使用已打开的窗口。") from None
        self._lock_file = lock
        self._logger = configure_logging(self.data_dir / "logs")
        self._records = self._services.records(self.data_dir / "records.sqlite3")
        recovered = self._records.mark_interrupted()
        if recovered:
            self._feedback = f"已保留上次中断的 {recovered} 条记录，请在测试记录中复核"
        self._logger.info("客户端控制器已启动")

    def _run(self) -> None:
        try:
            self._initialize()
            self._initialized = True
            self._publish(force=True)
            while not self._closed:
                try:
                    while True:
                        name, kwargs = self._commands.get_nowait()
                        token = kwargs.pop("command_token", None)
                        accepted = False
                        try:
                            self._dispatch(name, kwargs)
                            accepted = True
                        except CommandRejected as error:
                            self._error(error)
                        except Exception as error:
                            self._error(error)
                            if self._active:
                                self._round_issue("操作未能完成")
                        finally:
                            if token is not None:
                                self._emit("command_done", {"token": token, "accepted": accepted})
                        if self._closed:
                            break
                except Empty:
                    pass
                if not self._closed:
                    try:
                        self._tick()
                    except Exception as error:
                        self._error(error)
                        if self._active:
                            self._round_issue("后台处理异常")
                        elif self._attempt is None:
                            self._phase = "error"
                    self._publish()
                    self._wake.wait(0.01)
                    self._wake.clear()
        except Exception as error:
            self._error(error)
        finally:
            try:
                self._dispose()
            finally:
                self._closed = True
                self._phase = "closed"
                self._publish(force=True)
                self._emit("closed", None)

    @property
    def _active(self) -> bool:
        return self._attempt is not None and self._final_payload is None

    def _error(self, error: object) -> None:
        text = redact(error)
        self._feedback = text
        self._logger.warning(
            "操作异常：%s；诊断=%s%s",
            text,
            self._diagnostic_context(),
            "\n" + exception_details(error) if isinstance(error, BaseException) else "",
        )
        self._emit("error", text)
        self._publish(force=True)

    def _diagnostic_context(self) -> str:
        """将测试编号与视频流对应；仅在生命周期事件及异常时生成。"""
        attempt = self._attempt or {}
        frame = self._latest
        context = {
            key: attempt.get(key) for key in ("attempt_id", "class_id", "group_id", "station_id")
        }
        context.update(
            device=self._device_name,
            exercise=self._exercise,
            phase=self._phase,
            stream_id=self._stream_id,
            frame_sequence=getattr(frame, "sequence", None),
            frame_source_pts=getattr(frame, "source_pts", None),
            last_frame_age=round(self._clock() - received_time(frame, self._connected_at), 3),
            video_path=str(getattr(self._recorder, "last_path", None) or ""),
        )
        snapshot = getattr(self._feed, "diagnostic_snapshot", None)
        if snapshot is not None:
            try:
                context["camera"] = snapshot()
            except Exception as error:
                context["camera_diagnostic_error"] = exception_details(error)
        return redact(json.dumps(context, ensure_ascii=False, default=str))

    def _round_issue(self, reason: str) -> None:
        """异常只暂停动作确认，不能改变本轮起点、截止时间或已确认次数。"""
        if not self._active:
            return
        if self._exercise == "pullup" and self._session.started_at is None:
            self._session.interrupt_preparation()
            self._pullup_events()
        reason = redact(reason)
        if reason not in self._session_values()["review_reasons"]:
            self._logger.warning(
                "测试异常，计时继续：原因=%s；诊断=%s", reason, self._diagnostic_context()
            )
            self._session.review(reason)
        if self._exercise == "jump_rope" and self._session.started_at is None:
            self._feedback = f"{reason}；请检查后重新站稳"
        else:
            self._feedback = f"{reason}；计时继续，请老师复核"

    def _require_idle(self) -> None:
        if self._active or self._phase == "saving":
            raise CommandRejected("请先结束并保存本轮测试。")
        if self._attempt is not None:
            raise CommandRejected("请先处理本轮结果，再点击下一位。")

    def _dispatch(self, name: str, args: dict[str, Any]) -> None:
        if name == "connect":
            self._connect(**args)
        elif name == "set_exercise":
            self._require_idle()
            self._set_exercise(args["exercise"])
        elif name == "prepare":
            self._prepare(**args)
        elif name == "configure_jump_rope":
            self._configure_jump_rope(**args)
        elif name == "arm_group":
            if not self._synchronised or not self._active:
                raise CommandRejected("当前机位未在同步准备阶段。")
            try:
                self._session.start_synchronised(
                    args["start_at"], self._clock(), require_ready=args.get("require_ready", True)
                )
            except ValueError as error:
                raise CommandRejected(str(error)) from error
            self._group_start_at = args["start_at"]
            self._shared_started_at = args["started_at"]
        elif name == "stop":
            self._stop(**args)
        elif name == "next":
            self._next()
        elif name == "set_bar":
            self._set_bar(args["line"], args.get("region"), args.get("frame_context"))
        elif name == "disconnect":
            self._require_idle()
            self._disconnect()
        elif name == "retry_save":
            if self._active:
                self._checkpoint(force=True)
            else:
                self._save_final()
        elif name == "test_speech":
            if self._active or (self._cues and self._cues.result_pending):
                raise CommandRejected("请等待本轮测试和结果播报完成。")
            if self._speaker is None:
                self._speaker = self._services.speaker()
            self._speaker.play("语音播报测试。准备测试，五，四，三，二，一，开始。")
        elif name == "shutdown":
            self._closing = True
            self._shutdown_at = self._clock()
            self._stop()
        else:
            raise CommandRejected("不支持的客户端操作。")
        self._publish(force=True)

    def _connect(
        self,
        source: int | str,
        device_name: str = "",
        device_key: str = "",
        exercise: str = "situp",
        speech_enabled: bool = False,
    ) -> None:
        self._require_idle()
        self._disconnect()
        self._source = resolve_camera_source(source)
        self._device_name = device_name or "摄像头"
        self._device_key = device_key
        self._phase = "connecting"
        self._feedback = "正在连接摄像头"
        self._publish(force=True)
        self._feed = self._services.feed(
            self._source,
            retry=True,
            hardware_decode=True,
            **({"decode_max_side": 960} if self._managed else {}),
        )
        try:
            self._feed.__enter__()
        except Exception:
            self._feed = None
            self._phase = "error"
            raise
        self._origin = self._connected_at = self._clock()
        self._set_exercise(exercise)
        if speech_enabled:
            self._ensure_speaker()

    def _ensure_speaker(self) -> None:
        """在连接设备时预热，轮次之间复用语音进程。"""
        if self._speaker is not None and getattr(self._speaker, "failed", False):
            self._speaker.__exit__(None, None, None)
            self._speaker = None
        if self._speaker is None:
            try:
                self._speaker = self._services.speaker()
            except Exception as error:
                self._error(f"中文语音暂不可用，本轮继续使用画面提示：{redact(error)}")

    def _close_worker(self) -> None:
        worker, self._worker = self._worker, None
        self._model_ready = False
        self._result_frame = self._landmarks = None
        if worker is not None:
            worker.close()

    def _set_exercise(self, exercise: str) -> None:
        if exercise not in EXERCISE_NAMES:
            raise CommandRejected("请选择有效的测试项目。")
        self._close_worker()
        self._exercise = exercise
        self._session = None
        self._last_submit = None
        self._inference_rate.reset()
        self._last_observed_at = None
        self._bar_line = self._test_region = None
        self._last_display = None
        if self._feed is None:
            self._phase = "idle"
            return
        if not DEFAULT_MODEL.is_file() or (
            exercise == "pullup" and not DEFAULT_FACE_MODEL.is_file()
        ):
            self._phase = "error"
            self._feedback = "缺少识别模型，请按安装说明准备模型后重新连接。"
            self._emit("error", self._feedback)
            return
        if exercise == "situp":
            self._worker = self._services.situp_worker(
                DEFAULT_MODEL,
                situp_candidates=True,
                _max_side=960,
            )
        elif exercise == "pullup":
            self._worker = self._services.pullup_worker(
                DEFAULT_MODEL, DEFAULT_FACE_MODEL, PullUpSession().config
            )
        else:
            self._worker = self._services.jump_rope_worker(DEFAULT_MODEL, num_poses=2)
        self._worker.__enter__()
        self._feedback = "请确认横杠和测试区" if exercise == "pullup" else "正在加载识别模型"
        self._phase = "ready" if self._latest is not None else "connecting"

    def _set_bar(
        self, line: list[float], region: list[float] | None, frame_context: tuple | None
    ) -> None:
        self._require_idle()
        if (
            self._exercise != "pullup"
            or self._worker is None
            or self._latest is None
            or self._feed is None
            or self._feed.error
        ):
            raise CommandRejected("请先连接引体向上的摄像头画面。")
        latest = self._feed.latest
        if latest is None:
            raise CommandRejected("请等待摄像头画面。")
        frame = latest[1]
        height, width = frame.shape[:2]
        current = (self._device_key, stream_identity(latest), width, height)
        if frame_context is not None and tuple(frame_context) != current:
            raise CommandRejected("摄像头画面已变化，请重新确认横杠和测试区。")
        if region is None:
            raise CommandRejected("请框选引体向上测试区。")
        try:
            bar = BarLine(*line).validate(frame)
            region = validate_test_region(region, frame, bar)
        except TypeError as error:
            raise CommandRejected("横杠需要四个有效坐标。") from error
        except ValueError as error:
            raise CommandRejected(str(error)) from error
        self._worker.set_bar(bar, frame, region=region)
        self._bar_line = [bar.x1, bar.y1, bar.x2, bar.y2]
        self._test_region = list(region)
        self._model_ready = False
        self._last_submit = None
        self._result_frame = self._landmarks = None
        self._feedback = "横杠和测试区已确认，正在加载识别模型"

    def _prepare(
        self,
        student_id: str = "",
        student_name: str = "",
        retry_of: str | None = None,
        recording_enabled: bool = True,
        speech_enabled: bool = True,
        recording_dir: str | None = None,
        synchronised: bool = False,
        attempt_record: dict[str, Any] | None = None,
        class_id: str | None = None,
        jump_rope_facing: str | None = None,
        jump_rope_hue: int | None = None,
    ) -> None:
        self._require_idle()
        if synchronised and (not self._managed or self._exercise != "situp"):
            raise CommandRejected("同步准备只用于受统一管理的仰卧起坐机位。")
        if self._feed is None or self._latest is None or self._feed.error:
            raise CommandRejected("请先连接可用的摄像头画面。")
        if self._clock() - received_time(self._latest, 0) > 1:
            raise CommandRejected("摄像头画面已超时，请重新连接。")
        if self._exercise == "pullup" and (self._bar_line is None or self._test_region is None):
            raise CommandRejected("请先确认横杠和测试区。")
        if not self._model_ready or self._worker is None:
            raise CommandRejected("请等待识别模型就绪。")
        rope_session = None
        if self._exercise == "jump_rope":
            try:
                rope_session = JumpRopeSession(facing=jump_rope_facing, rope_hue=jump_rope_hue)
            except ValueError as error:
                raise CommandRejected(str(error)) from error
        self._attempt = attempt_record or self._records.create_attempt(
            self._exercise,
            student_id.strip(),
            student_name.strip(),
            self._device_name,
            retry_of=retry_of,
            recording_enabled=recording_enabled,
            **({"class_id": class_id} if class_id else {}),
        )
        self._synchronised = synchronised
        self._form_feedback = FormFeedback()
        self._group_start_at = self._shared_started_at = None
        self._final_payload = None
        self._record_status = "saved"
        self._recording_enabled = recording_enabled
        self._recording_status = "recording" if recording_enabled else "disabled"
        self._last_checkpoint = None
        self._stop_at = None
        self._last_submit = None
        self._result_frame = self._landmarks = None
        self._last_observed_at = None
        self._last_recorded_frame = None
        self._attached_video = None
        # Establish the session before any optional audio/video allocation. A
        # failing recorder must still leave a persistable, unstarted attempt.
        if self._exercise == "situp":
            self._session = CameraAttempt(
                basic_mode=True, **({"prep_seconds": 0} if synchronised else {})
            )
            self._session.start(self._clock())
            self._session.start_allowed = not synchronised
        elif rope_session is not None:
            self._session = rope_session
        else:
            self._session = PullUpSession()
        if speech_enabled:
            self._ensure_speaker()
        elif self._speaker is not None and self._speaker.busy:
            self._speaker.stop()
        self._cues = None
        if speech_enabled and self._speaker:
            self._cues = TestSpeech(
                self._speaker, **({"countdown_seconds": COUNTDOWN_SECONDS} if rope_session else {})
            )
        now = self._clock()
        if self._exercise == "situp":
            self._worker.flush(reset_model=False)
            if self._cues:
                self._cues.event("countdown", "5")
        elif self._exercise == "jump_rope":
            self._worker.flush(reset_model=False)
        else:
            self._worker.reset()
        self._phase = "prep" if self._exercise == "situp" else "waiting"
        self._logger.info("测试准备：诊断=%s", self._diagnostic_context())
        self._feedback = (
            "请在垫上做好准备，让肩、髋、膝清晰入镜"
            if self._exercise == "situp"
            else self._session.feedback
        )
        self._video_start_error = ""
        if recording_enabled:
            try:
                directory = (
                    Path(recording_dir or self.data_dir / "attempts") / self._attempt["attempt_id"]
                )
                self._recorder = self._services.recorder(
                    directory, source=self._source, camera=self._feed
                )
                if getattr(self._recorder, "raw_stream", False):
                    self._recorder.start(now, self._exercise)
            except Exception as error:
                self._logger.error(
                    "录像启动异常：诊断=%s\n%s",
                    self._diagnostic_context(),
                    exception_details(error),
                )
                self._video_start_error = f"无法启动录像：{redact(error)}"
                self._recording_status = "failed"
                self._error(self._video_start_error)
        self._checkpoint(force=True)

    def _configure_jump_rope(self, facing: str | None, rope_hue: int | None) -> None:
        if not self._active or self._exercise != "jump_rope" or self._session.phase != "waiting":
            raise CommandRejected("请在跳绳准备期间调整朝向和绳色。")
        try:
            self._session.configure(facing=facing, rope_hue=rope_hue)
        except ValueError as error:
            raise CommandRejected(str(error)) from error
        self._feedback = self._session.feedback

    def _session_values(self) -> dict[str, Any]:
        now = self._clock()
        if self._session is None:
            return dict(
                count=None,
                elapsed=0.0,
                started=False,
                phase=self._phase,
                review_reasons=[],
                end_reason="",
                remaining=60 if self._exercise != "pullup" else None,
            )
        if self._exercise == "situp":
            state = self._session.snapshot(now, finalize=False)
            return dict(
                count=state.result.count if state.test_started else None,
                elapsed=state.elapsed_seconds,
                started=state.test_started,
                phase=state.phase,
                review_reasons=list(state.review_reasons),
                end_reason=state.end_reason,
                remaining=state.remaining_seconds,
            )
        session = self._session
        started = session.started_at is not None
        if self._exercise == "jump_rope":
            return dict(
                count=session.count if started else None,
                elapsed=session.elapsed(now),
                started=started,
                phase=session.phase,
                review_reasons=list(session.reviews),
                end_reason=session.reason,
                remaining=session.remaining(now),
            )
        return dict(
            count=session.count if started else None,
            elapsed=session.elapsed(now - self._origin),
            started=started,
            phase=session.phase,
            review_reasons=list(session.reviews),
            end_reason=session.reason,
            remaining=None,
        )

    def _checkpoint(self, *, force: bool = False) -> None:
        if not self._active:
            return
        values = self._session_values()
        key = (values["count"], values["started"], values["phase"], tuple(values["review_reasons"]))
        if (
            not force
            and key == self._last_checkpoint
            and self._clock() - self._last_checkpoint_at < 1
        ):
            return
        self._last_checkpoint = key
        self._last_checkpoint_at = self._clock()
        try:
            video = getattr(self._recorder, "last_path", None)
            if video is not None and str(video) != self._attached_video:
                self._records.attach_video(self._attempt["attempt_id"], str(video))
                self._attached_video = str(video)
            self._records.checkpoint(
                self._attempt["attempt_id"],
                **{
                    k: values[k] for k in ("count", "elapsed", "started", "phase", "review_reasons")
                },
                **(
                    {"shared_started_at": self._shared_started_at}
                    if self._shared_started_at
                    else {}
                ),
            )
            self._record_status = "saved"
        except Exception as error:
            self._record_status = "failed"
            self._error(f"测试记录写入失败：{redact(error)}。已保留屏幕次数，请重试保存。")
            self._round_issue("测试记录写入失败")

    def _stop(self, cutoff: float | None = None, review_reason: str = "") -> None:
        if not self._active:
            return
        if self._stop_at is None or self._exercise != "jump_rope":
            stop_at = cutoff if cutoff is not None else self._clock()
            if self._exercise == "jump_rope" and self._session.phase == "prep":
                self._advance_jump_rope(stop_at)
            self._stop_at = stop_at
        if review_reason:
            self._session.review(review_reason)
        if self._exercise == "jump_rope":
            self._session.set_cutoff(self._stop_at)
        if not self._session_values()["started"]:
            self._finish("manual" if self._exercise == "pullup" else "early_stop")
        else:
            self._feedback = "正在处理结束前的识别画面"

    def _finish(self, reason: str | None = None, review_reason: str = "") -> None:
        if not self._active:
            return
        now = self._clock()
        if self._stop_at is not None and reason in ("early_stop", "manual"):
            now = min(now, self._stop_at)
        if self._exercise == "jump_rope" and self._session.deadline is not None:
            now = min(now, self._session.deadline)
        if review_reason:
            self._session.review(review_reason)
        if reason:
            if self._exercise != "pullup":
                self._session.finish(reason, now)
            else:
                self._session.finish(now - self._origin, reason)
        values = self._session_values()
        log = (
            self._logger.warning
            if values["end_reason"] == "equipment_interrupted"
            else self._logger.info
        )
        log(
            "测试结束：原因=%s；次数=%s；用时=%.3f 秒；复核原因=%s；诊断=%s",
            status_name(values["end_reason"]),
            values["count"],
            values["elapsed"],
            redact(review_reason),
            self._diagnostic_context(),
        )
        self._final_payload = {
            k: values[k] for k in ("count", "elapsed", "started", "end_reason", "review_reasons")
        }
        if self._shared_started_at:
            self._final_payload["shared_started_at"] = self._shared_started_at
        self._phase = "saving"
        self._record_status = "saving"
        self._recording_status = "saving" if self._recording_enabled else "disabled"
        self._feedback = "测试结束，正在保存"
        self._publish(force=True)
        if self._exercise == "pullup":
            self._pullup_events()
        if self._worker is not None:
            if self._exercise != "pullup":
                self._worker.flush(reset_model=False)
            else:
                self._worker.reset()
        video_path = None
        video_error = getattr(self, "_video_start_error", "")
        if self._recorder is not None:
            try:
                if getattr(self._recorder, "raw_stream", False):
                    self._recorder.note(
                        now,
                        ["测试结束"],
                        count=values["count"],
                        final=True,
                        phase="finished",
                        end_reason=values["end_reason"],
                    )
                self._recorder.finish()
                video_path = self._recorder.last_saved_path
                video_error = str(self._recorder.error or video_error)
                if not video_path and not video_error:
                    video_error = "本轮未生成可用录像"
            except Exception as error:
                self._logger.error(
                    "录像收尾异常：诊断=%s\n%s",
                    self._diagnostic_context(),
                    exception_details(error),
                )
                video_error = f"录像收尾失败：{redact(error)}"
            self._recorder = None
        self._final_payload.update(
            video_path=str(video_path) if video_path else None,
            video_error=video_error,
            recording_enabled=self._recording_enabled,
        )
        self._recording_status = (
            ("failed" if video_error else "saved") if self._recording_enabled else "disabled"
        )
        if video_error:
            self._logger.warning(
                "本轮录像保存异常：原因=%s；测试编号=%s；录像路径=%s",
                redact(video_error),
                self._attempt["attempt_id"],
                redact(video_path or ""),
            )
        self._save_final()
        if self._cues and self._exercise == "situp":
            text = situp_result_announcement(
                values["count"] or 0,
                values["started"],
                values["end_reason"],
                review=bool(values["review_reasons"]),
            )
            self._cues.event("finish", text)
        elif self._cues and self._exercise == "jump_rope":
            score = (
                f"本次已确认{values['count']}次跳绳。"
                if values["started"]
                else "测试未开始，无成绩。"
            )
            review = "请老师复核成绩。" if values["review_reasons"] else ""
            self._cues.event("finish", f"测试结束。{score}{review}")
        self._phase = "finished"
        self._stop_at = None
        self._last_display = None

        self._publish(force=True)

    def _save_final(self) -> None:
        if self._final_payload is None or self._attempt is None:
            return
        try:
            self._attempt = self._records.finish(self._attempt["attempt_id"], **self._final_payload)
            self._record_status = "saved"
            self._feedback = "本轮已保存，请确认结果或稍后复核"
            self._emit("saved", dict(self._attempt))
        except Exception as error:
            self._record_status = "failed"
            self._feedback = f"测试记录保存失败：{redact(error)}。请重试保存。"
            self._error(self._feedback)

    def _next(self) -> None:
        if not self._can_next():
            raise CommandRejected("请等待记录保存完成；保存失败时请先重试保存。")
        self._attempt = self._session = self._final_payload = None
        self._record_status = self._recording_status = "not_started"
        self._result_frame = self._landmarks = None
        self._last_submit = None
        self._inference_rate.reset()
        self._synchronised = False
        self._group_start_at = self._shared_started_at = None
        self._phase = "ready" if self._feed else "idle"
        self._feedback = "请填写下一位学生信息"
        self._last_display = None
        if self._worker is None and self._feed is not None:
            self._set_exercise(self._exercise)

    def _can_next(self) -> bool:
        return bool(
            self._attempt is not None
            and self._final_payload is not None
            and self._record_status == "saved"
        )

    def _pullup_events(self) -> None:
        for kind, text in self._session.drain_events():
            if self._cues:
                self._cues.event(kind, text)

    def _consume(self, result: Any, now: float) -> None:
        if self._worker is None:
            return
        if result.generation != self._worker.stats["generation"]:
            return
        if stream_identity(result.metadata) != self._stream_id:
            return
        result.raise_for_error()
        self._model_ready = True
        self._inference_rate.record(now)
        if self._exercise == "pullup" and self._worker.bar.failed:
            self._bar_line = self._test_region = None
            self._model_ready = False
            if not self._active:
                self._result_frame = self._landmarks = None
                self._feedback = self._worker.bar.issue or "请重新确认横杠和测试区"
                return
        if not self._active:
            if self._attempt is None:
                self._feedback = (
                    "请手持跳绳，点击准备本轮"
                    if self._exercise == "jump_rope"
                    else "已就绪，可以准备测试"
                )
            return
        sample = result.metadata
        if self._exercise == "jump_rope":
            if not self._session.accepts_frame(sample[0]):
                return
        elif self._stop_at is not None and sample[0] >= self._stop_at:
            return
        if self._exercise == "pullup" and self._session.started_at is not None:
            start_at = self._origin + self._session.started_at
            if min(sample[0], received_time(sample, sample[0])) < start_at:
                return
        # Cold-start frames cannot establish readiness. A completed in-budget
        # pre-deadline frame is still accepted after the UI clock reaches zero.
        if now - received_time(sample, sample[0]) > (1.5 if self._exercise == "pullup" else 0.75):
            self._feedback = "正在等待新的识别画面"
            return
        self._last_observed_at = sample[0]
        before = self._session_values()
        if self._exercise == "situp":
            if self._cues and before["phase"] in ("prep", "waiting"):
                self._cues.event("countdown", str(before["remaining"]))
                self._session.start_allowed = (
                    not self._synchronised and not self._cues.preparation_pending
                )
            self._session.update(result.poses, sample[0], now)
            self._landmarks = self._session.landmarks
            self._feedback = self._session.feedback
        elif self._exercise == "jump_rope":
            self._session.add_pose(sample[0], result.poses, now, image=sample[1])
            self._landmarks = result.poses[0] if len(result.poses) == 1 else None
            self._feedback = self._session.feedback
        else:
            self._session.update(
                result.poses.observation,
                sample[0] - self._origin,
                auto_reset=False,
                cue_now=now - self._origin,
            )
            self._landmarks = result.poses.snapshot.landmarks
            self._feedback = self._session.feedback
            if self._session.phase != "finished":
                self._pullup_events()
        self._result_frame = sample
        after = self._session_values()
        if self._exercise == "situp":
            self._form_feedback.observe(
                self._session.snapshot(now, finalize=False).result,
                running=after["phase"] == "running",
                captured_at=sample[0],
            )
        if self._exercise == "situp" and self._cues:
            if after["started"] and not before["started"]:
                self._cues.event("start", "开始")
            elif (after["count"] or 0) > (before["count"] or 0):
                self._cues.event("count", str(after["count"]))
            self._cues.observe_form(
                self._session.snapshot(now, finalize=False).result,
                running=after["phase"] == "running",
            )
        if (
            self._exercise == "jump_rope"
            and self._cues
            and (after["count"] or 0) > (before["count"] or 0)
        ):
            self._cues.event("count", str(after["count"]))
        rope_cutoff = None
        if self._exercise == "jump_rope" and self._session.deadline is not None:
            rope_cutoff = min(self._session.deadline, self._stop_at or float("inf"))
        if (
            self._recorder is not None
            and getattr(self._recorder, "raw_stream", False)
            and (rope_cutoff is None or sample[0] < rope_cutoff)
        ):
            self._recorder.note(
                sample[0],
                [self._feedback],
                frame=sample,
                count=after["count"],
                phase=after["phase"],
                inference_skipped=self._worker.stats.get("skipped", 0),
            )
        if after["phase"] == "finished":
            self._finish()
        else:
            self._checkpoint()

    def _tick(self) -> None:
        now = self._clock()
        try:
            self._tick_devices(now)
        finally:
            # 即使取流、识别、绘制或录像失败，本轮时钟也必须独立推进。
            now = self._clock()
            self._advance_round(now)
            if self._active:
                self._phase = self._session_values()["phase"]
        if self._closing and not self._active:
            if self._attempt is not None and self._record_status == "failed":
                self._closing = False
                self._error("成绩尚未保存，请重试保存后再关闭。")
            elif not (self._cues and self._cues.result_pending) or now - self._shutdown_at >= 30:
                self._closed = True

    def _advance_round(self, now: float) -> None:
        """只按单调时钟和主动结束请求收尾，短暂排空截止前的识别任务。"""
        if not self._active:
            return
        if self._exercise == "jump_rope":
            self._advance_jump_rope(now)
            return
        if (
            self._exercise == "situp"
            and not self._synchronised
            and not self._session_values()["started"]
            and self._stop_at is None
        ):
            if self._cues:
                self._cues.event("countdown", str(self._session_values()["remaining"]))
            self._session.start_allowed = not (self._cues and self._cues.preparation_pending)
            if (
                self._worker is not None
                and self._model_ready
                and self._feed is not None
                and not self._feed.error
                and self._session.advance_preparation(now)
            ):
                self._feedback = "测试进行中"
                if self._cues:
                    self._cues.event("start", "开始")
                self._checkpoint(force=True)
        if self._exercise == "pullup" and self._session.phase == "confirming":
            if (
                self._stop_at is None
                and self._worker is not None
                and not self._worker.bar.failed
                and self._feed is not None
                and not self._feed.error
            ):
                previous_phase = self._session.phase
                self._session.advance_preparation(
                    now - self._origin,
                    speech_pending=bool(self._cues and self._cues.pullup_prepare_pending),
                )
                if self._session.phase != previous_phase:
                    self._feedback = self._session.feedback
                    self._pullup_events()
                    self._checkpoint(force=True)
        deadline = self._session.deadline if self._exercise == "situp" else None
        manual = self._stop_at is not None and (deadline is None or self._stop_at < deadline)
        cutoff = self._stop_at if manual else deadline
        if cutoff is None or now < cutoff:
            return
        pending = self._worker is not None and self._worker.pending_before(self._last_timestamp)
        if pending and now - cutoff <= (0.75 if self._exercise == "situp" else 1.5):
            return
        review = "结束时仍有待识别画面，请复核录像" if pending else ""
        if manual:
            self._finish("early_stop" if self._exercise == "situp" else "manual", review)
        else:
            if review:
                self._session.review(review)
            self._session.snapshot(deadline, finalize=True)
            self._finish()

    def _advance_jump_rope(self, now: float) -> None:
        session = self._session
        if session.started_at is None:
            was_counting_down = self._phase == "prep"
            before = session.feedback
            started = False
            if self._worker is not None and self._model_ready:
                started = session.advance_preparation(now)
            elif session.phase == "prep":
                session.invalidate_camera()
            if session.feedback != before and self._worker is not None:
                self._feedback = session.feedback
            if self._cues:
                if started or (was_counting_down and session.phase != "prep"):
                    self._cues.cancel_preparation()
                if started:
                    self._cues.event("start", "开始")
                elif session.phase == "prep":
                    self._cues.event("countdown", str(session.remaining(now)))
            self._checkpoint(force=started)
            return

        deadline = session.deadline
        manual = self._stop_at is not None and self._stop_at < deadline
        cutoff = self._stop_at if manual else deadline
        if now < cutoff:
            self._checkpoint()
            return
        self._feedback = "正在处理结束前的识别画面"
        pending = self._worker is not None and self._worker.pending_before(self._last_timestamp)
        drained = now - cutoff
        if self._worker is not None and self._feed is not None and not self._feed.error:
            if drained < POST_CUTOFF_SECONDS or (pending and drained < DRAIN_SECONDS):
                return
        review = "结束时仍有待识别画面，请复核录像" if pending else ""
        self._finish("early_stop" if manual else "completed", review)

    def _tick_devices(self, now: float) -> None:
        if self._cues:
            self._cues.poll()
        if self._feed is not None:
            latest = self._feed.latest
            fault = self._feed.error or (
                "摄像头画面读取超时，请检查设备后重新连接。"
                if now - received_time(latest, self._connected_at)
                > (5 if self._latest is None else 3 if self._exercise == "situp" else 1)
                else ""
            )
            if latest is not None and latest is not self._latest:
                token = stream_identity(latest)
                shape = latest[1].shape[:2]
                changed = self._stream_id is not None and token != self._stream_id
                resized = self._shape is not None and shape != self._shape
                if changed or resized:
                    if self._active:
                        self._round_issue("摄像头连接或分辨率已改变")
                        if self._exercise == "jump_rope":
                            self._session.invalidate_camera()
                    self._bar_line = self._test_region = None
                    self._model_ready = False
                    self._last_submit = self._result_frame = self._landmarks = None
                    if self._worker:
                        if self._exercise == "pullup":
                            self._worker.invalidate("摄像头画面已改变，请重新确认横杠和测试区")
                        else:
                            self._worker.flush()
                self._stream_id, self._shape = token, shape
                self._latest = latest
                if self._phase in ("connecting", "error") and not fault:
                    self._phase = "ready"
            if fault:
                if self._active:
                    self._round_issue(fault)
                    if self._exercise == "jump_rope" and self._session.started_at is None:
                        self._session.invalidate_camera()
                elif self._attempt is None:
                    self._phase, self._feedback = "error", fault
            if self._worker is not None and not fault:
                result = self._worker.take_result()
                if result is not None:
                    try:
                        self._consume(result, now)
                    except Exception as error:
                        self._error(error)
                        if self._active:
                            self._round_issue(f"识别异常：{redact(error)}")
                        self._close_worker()
                        if (
                            self._active
                            and self._exercise == "jump_rope"
                            and self._session.started_at is None
                        ):
                            self._feedback = "姿态识别已停止，请结束本轮后重新准备"
                if self._worker is not None and self._active and self._exercise == "situp":
                    values = self._session_values()
                    if self._cues and values["phase"] == "prep":
                        self._cues.event("countdown", str(values["remaining"]))
                    deadline = self._session.deadline
                    reached = deadline is not None and now >= deadline
                else:
                    reached = False
                allow_submit = self._active or self._attempt is None
                rope_attempt = self._exercise == "jump_rope" and self._active
                if (
                    self._worker is not None
                    and latest is not None
                    and latest is not self._last_submit
                    and allow_submit
                    and not reached
                    and (self._stop_at is None or rope_attempt)
                    and (not rope_attempt or self._session.accepts_frame(latest[0]))
                ):
                    self._last_timestamp = max(
                        self._last_timestamp + 1, round((latest[0] - self._origin) * 1000)
                    )
                    if self._exercise == "situp":
                        self._worker.submit(latest[1], self._last_timestamp, metadata=latest)
                    elif self._exercise == "jump_rope":
                        if rope_attempt:
                            before = self._session.feedback
                            self._session.add_frame(latest[0], latest[1])
                            if self._session.feedback != before:
                                self._feedback = self._session.feedback
                        self._worker.submit(latest[1], self._last_timestamp, metadata=latest)
                    elif self._bar_line is not None:
                        self._worker.submit(
                            latest[1],
                            self._last_timestamp,
                            latest[0] - self._origin,
                            running=self._active and self._session.phase == "running",
                            metadata=latest,
                        )
                    self._last_submit = latest
            if self._latest is not None:
                self._display_and_record()

    def _display_and_record(self) -> None:
        now = self._clock()
        sample = self._latest
        jump_rope = self._exercise == "jump_rope"
        # 原码流录像单独接收所有包；只限制预览绘制，不限制采集或推理。
        usb_recording = (
            self._active
            and self._recorder is not None
            and not getattr(self._recorder, "raw_stream", False)
        )
        if jump_rope and usb_recording:
            self._write_usb_frame(sample, sample[1])
        if self._active and self._recorder is not None and self._recorder.error:
            self._recording_status = "failed"
        if (
            jump_rope or (self._managed and not usb_recording)
        ) and now - self._last_preview_at < 1 / 30:
            return
        values = self._session_values()
        matching = self._result_frame is sample
        signature = (id(sample), matching, values["count"], self._phase, self._feedback)
        if signature == self._last_display:
            return
        self._last_display = signature
        self._last_preview_at = now
        frame = sample[1]
        landmarks = self._landmarks if matching else None
        if self._managed and not usb_recording:
            import cv2
            from sport_vision.exercises.situp_counter import Landmark

            height, width = frame.shape[:2]
            ratio = min(1.0, 800 / width, 600 / height)
            if ratio < 1:
                new_width, new_height = round(width * ratio), round(height * ratio)
                frame = cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_AREA)
                landmarks = (
                    [
                        Landmark(p.x * new_width / width, p.y * new_height / height, p.visibility)
                        for p in landmarks
                    ]
                    if landmarks
                    else None
                )
            else:
                frame = frame.copy()
            if landmarks:
                draw_overlay(frame, landmarks, [])
        else:
            frame = frame.copy()
            draw_overlay(frame, landmarks, [self._feedback] if self._feedback else [])
        if usb_recording and not jump_rope:
            self._write_usb_frame(sample, frame)
        self._emit("frame", frame)

    def _write_usb_frame(self, sample: Any, image: Any) -> None:
        if sample is not self._last_recorded_frame:
            self._recorder.set_fps(self._feed.fps)
            self._recorder.write(image, sample[0], self._exercise)
            self._last_recorded_frame = sample

    def _publish(self, *, force: bool = False) -> None:
        now = self._clock()
        if not force and now - self._last_state_at < 0.1:
            return
        self._last_state_at = now
        values = self._session_values()
        height, width = self._shape or (0, 0)
        self._emit(
            "state",
            dict(
                phase=self._phase,
                exercise=self._exercise,
                initialized=self._initialized,
                count=values["count"],
                elapsed=values["elapsed"],
                remaining=values["remaining"],
                feedback=self._feedback,
                form_warning=(
                    dict(self._form_feedback.current)
                    if values["phase"] == "running" and self._form_feedback.current
                    else None
                ),
                attempt=dict(self._attempt) if self._attempt else None,
                record_status=self._record_status,
                recording_status=self._recording_status,
                can_next=self._can_next(),
                connected=self._feed is not None
                and self._latest is not None
                and not self._feed.error,
                source_open=self._feed is not None,
                model_ready=self._model_ready,
                bar_required=self._exercise == "pullup"
                and (self._bar_line is None or self._test_region is None),
                bar_line=self._bar_line,
                test_region=self._test_region,
                jump_rope_setup=(
                    dict(
                        facing=self._session.facing,
                        rope_hue=self._session.rope_hue,
                        detected_facing=self._session.detected_facing,
                        detected_rope_hue=self._session.detected_rope_hue,
                        editable=self._session.phase == "waiting",
                    )
                    if self._active and self._exercise == "jump_rope"
                    else None
                ),
                stream_id=self._stream_id,
                width=width,
                height=height,
                reviews=values["review_reasons"],
                device_key=self._device_key,
                device_name=self._device_name,
                closing=self._closing,
                person_ready=bool(
                    self._active
                    and self._exercise == "situp"
                    and self._session.ready
                    and self._session.readiness_at is not None
                    and 0 <= now - self._session.readiness_at <= 0.75
                ),
                readiness_at=(
                    self._session.readiness_at
                    if self._active and self._exercise == "situp"
                    else None
                ),
                scheduled_ready=bool(
                    self._active and self._exercise == "situp" and self._session.scheduled_ready
                ),
                scheduled_readiness_at=(
                    self._session.scheduled_readiness_at
                    if self._active and self._exercise == "situp"
                    else None
                ),
                observed_at=self._last_observed_at,
                scheduled_start=self._group_start_at,
                detection_fps=self._inference_rate.value(now) if self._worker else 0.0,
                receive_fps=getattr(self._feed, "receive_fps", 0.0) if self._feed else 0.0,
                inference_backend=self._worker.stats.get("backend", {}) if self._worker else {},
                decode_backend=getattr(self._feed, "decoder_backend", "software_decode"),
            ),
        )

    def _disconnect(self) -> None:
        self._close_worker()
        if self._feed is not None:
            self._feed.__exit__(None, None, None)
            self._feed = None
        self._latest = self._result_frame = self._landmarks = None
        self._stream_id = self._shape = self._bar_line = self._test_region = None
        self._last_submit = self._last_display = None
        self._phase = "idle"
        self._feedback = "请连接摄像头"

    def _dispose(self) -> None:
        for resource, method in ((self._recorder, "finish"), (self._worker, "close")):
            if resource is not None:
                try:
                    getattr(resource, method)()
                except Exception as error:
                    self._logger.warning("后台资源清理失败：%s", redact(error))
        for resource in (self._speaker, self._feed):
            if resource is not None:
                try:
                    resource.__exit__(None, None, None)
                except Exception as error:
                    self._logger.warning("后台资源关闭失败：%s", redact(error))
        if self._lock_file is not None:
            try:
                if os.name == "nt":
                    import msvcrt

                    self._lock_file.seek(0)
                    msvcrt.locking(self._lock_file.fileno(), msvcrt.LK_UNLCK, 1)
            finally:
                self._lock_file.close()
                self._lock_file = None
                for handler in list(self._logger.handlers):
                    self._logger.removeHandler(handler)
                    handler.close()
