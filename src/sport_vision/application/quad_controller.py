"""多机位屏障：一个单调时钟起点，各机位独立采集、计数和收尾。"""

from collections.abc import Callable
from datetime import datetime, timedelta
import logging
from math import ceil
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread
from time import monotonic
from typing import Any

from sport_vision.application.controller import StationController
from sport_vision.application.diagnostics import redact
from sport_vision.speech.situp_speech import CameraSpeech, TestSpeech
from sport_vision.speech.bell import DeadlineBell
from sport_vision.speech.form_alerts import LaneFormSpeech, LaneWarning
from sport_vision.storage.client_records import ClientRecords
from sport_vision.storage.class_roster import ClassRoster, parse_roster


class QuadController:
    """由应用实例锁保护；子机位共享记录库，不单独执行启动恢复。"""

    def __init__(
        self,
        on_event: Callable[[str, Any], None],
        data_dir: Path,
        *,
        station_factory: Callable = StationController,
        clock: Callable[[], float] = monotonic,
        speaker_factory: Callable = CameraSpeech,
        bell_factory: Callable = DeadlineBell,
        enabled_lanes: tuple[int, ...] = (0, 1, 2, 3),
        start_thread: bool = True,
    ) -> None:
        if (
            not enabled_lanes
            or len(set(enabled_lanes)) != len(enabled_lanes)
            or any(type(lane) is not int or lane not in range(4) for lane in enabled_lanes)
        ):
            raise ValueError("请选择一至四个不同的有效机位。")
        self._emit, self.data_dir = on_event, Path(data_dir)
        self._factory, self._clock, self._speaker_factory = station_factory, clock, speaker_factory
        self._bell_factory, self._bell = bell_factory, None
        self._bell_rang = False
        self._bell_error_reported = False
        self._reset_pending = self._reset_clearing = False
        self._queue: Queue = Queue()
        self._wake = Event()
        self._thread = Thread(target=self._run, name="多人同步控制", daemon=True)
        self.stations: list = []
        self.states: list[dict] = [{} for _ in range(4)]
        self._configured_lanes = tuple(sorted(enabled_lanes))
        self._enabled_lanes = list(self._configured_lanes)
        self._records = None
        self._roster = None
        self._class_id = ""
        self._class_snapshot = None
        self._assigned: list[dict] = []
        self._next_pending = False
        self._rows: list[dict] = []
        self._pending: dict[str, tuple[int, str]] = {}
        self._failed_prepare: set[int] = set()
        self._phase = "idle"
        self._feedback = "请配置并连接摄像头"
        self._cancel_reason = ""
        self._prep_at = self._start_at = None
        self._shared_started_at = None
        self._ended_at = None
        self._closed = self._closing = self._children_closing = False
        self._child_closed: set[int] = set()
        self._speaker = self._cues = None
        self._prompt_pending = False
        self._announced = False
        self._form_alerts = LaneFormSpeech()
        self._speech_error_reported = False
        self._last_publish = -1.0
        self._logger = logging.getLogger("sport_vision.client")
        if start_thread:
            self._thread.start()

    def command(self, name: str, **kwargs: Any) -> None:
        if not self._closed:
            self._queue.put(("command", name, kwargs))
            self._wake.set()

    def close(self) -> None:
        self.command("shutdown")

    def _initialize(self) -> None:
        self._bell = self._bell_factory()
        self._records = ClientRecords(self.data_dir / "records.sqlite3")
        self._roster = ClassRoster(self.data_dir / "records.sqlite3")
        for lane in range(4):

            def receive(kind, value, lane=lane):
                if kind == "frame":
                    self._emit("frame", (lane, value))
                else:
                    self._queue.put(("child", lane, (kind, value)))
                    self._wake.set()

            self.stations.append(
                self._factory(
                    receive,
                    data_dir=self.data_dir,
                    managed_records=self._records,
                )
            )

    def _send(self, lane: int, command: str, **kwargs: Any) -> None:
        token = f"{command}:{lane}"
        self._pending[token] = (lane, command)
        self.stations[lane].command(command, command_token=token, **kwargs)

    def _run(self) -> None:
        try:
            self._initialize()
            while not self._closed:
                self._drain()
                try:
                    self._tick()
                except Exception as error:
                    self._error(error)
                    if self._phase not in {"scheduled", "running"}:
                        self._cancel("本组后台处理异常，请复核并重试保存")
                self._publish()
                self._wake.wait(0.02)
                self._wake.clear()
        except Exception as error:
            self._error(error)
            for station in self.stations:
                station.close()
            for station in self.stations:
                station._thread.join(timeout=15)
        finally:
            self._close_speaker()
            if self._bell is not None:
                self._bell.close()
            self._closed = True
            self._emit("closed", None)

    def _close_speaker(self) -> None:
        speaker, self._speaker, self._cues = self._speaker, None, None
        if speaker:
            try:
                speaker.__exit__(None, None, None)
            except Exception as error:
                self._error(f"语音资源关闭失败：{redact(error)}")

    def _ensure_speaker(self) -> None:
        if self._speaker is not None and getattr(self._speaker, "failed", False):
            self._close_speaker()
        if self._speaker is None:
            self._speaker = self._speaker_factory()

    def _drain(self) -> None:
        while True:
            try:
                category, key, value = self._queue.get_nowait()
            except Empty:
                return
            try:
                if category == "child":
                    self._child_event(key, *value)
                else:
                    self._command(key, value)
            except ValueError as error:
                self._error(error)
            except Exception as error:
                self._error(error)
                if self._rows and self._phase not in {"finished", "idle", "scheduled", "running"}:
                    self._cancel("本组操作异常，已结束，请复核各路结果")

    def _error(self, error: object) -> None:
        self._feedback = redact(error)
        self._logger.warning("多人同步：%s", self._feedback)
        self._emit("error", self._feedback)

    def _child_event(self, lane: int, kind: str, value: Any) -> None:
        if kind == "state":
            self.states[lane] = value
            if (
                self._children_closing
                and value.get("closing") is False
                and lane not in self._child_closed
            ):
                if value.get("record_status") == "failed":
                    self._closing = self._children_closing = False
                    self._emit("close_rejected", "成绩尚未保存，请重试保存后关闭。")
        elif kind == "command_done":
            item = self._pending.pop(value["token"], None)
            if item and not value["accepted"]:
                if item[1] == "next" and self._next_pending:
                    self._next_pending = False
                    self._error("机位未能完成换组，请重试；本组结果仍保留。")
                if item[1] == "next" and self._reset_pending:
                    self._reset_pending = self._reset_clearing = False
                    self._error("机位未能完成复位，请重试；已有结果仍保留。")
                if item[1] == "prepare":
                    self._failed_prepare.add(lane)
                if item[1] in {"prepare", "arm_group"}:
                    self._cancel(f"{lane + 1} 号机位未能就绪，本组已取消，请重新准备")
        elif kind == "closed":
            self._child_closed.add(lane)
            if not self._children_closing:
                self._error(f"{lane + 1} 号机位已退出，请关闭客户端后重新启动。")
                if (
                    self._rows
                    and lane in self._active_lanes
                    and self._phase not in {"scheduled", "running", "finished"}
                ):
                    self._cancel("机位退出，本组已结束")
        elif kind == "error":
            self._error(f"{lane + 1} 号机位：{value}")

    def _command(self, name: str, args: dict) -> None:
        if name == "list_classes":
            self._emit("classes", self._roster.list_classes())
        elif name == "import_roster":
            try:
                self._require_class_idle()
                classes = self._roster.import_students(
                    parse_roster(Path(args["path"]), args.get("class_name", ""))
                )
                self._select_class(classes[0]["class_id"])
                self._emit("classes", self._roster.list_classes())
            finally:
                self._emit("roster_done", None)
        elif name == "select_class":
            self._require_class_idle()
            self._select_class(args.get("class_id", ""))
        elif name == "refresh_roster":
            self._refresh_class(assign=not self._rows, preserve_assignment=True)
            self._emit("classes", self._roster.list_classes())
        elif name == "configure_lanes":
            self._require_class_idle()
            if self._next_pending or any(
                row.get("source_open") or row.get("connected") or row.get("phase") == "connecting"
                for row in self.states
            ):
                raise ValueError("请先结束本组测试并断开摄像头，再更换机位。")
            lanes = args["enabled_lanes"]
            if (
                len(lanes) != len(self._configured_lanes)
                or any(type(lane) is not int or lane not in range(4) for lane in lanes)
                or len(set(lanes)) != len(lanes)
            ):
                raise ValueError(f"请选择 {len(self._configured_lanes)} 个不同的有效机位。")
            snapshot = self._roster.get_class(self._class_id) if self._class_id else None
            students = self._roster.next_students(self._class_id) if self._class_id else []
            self._configured_lanes = tuple(sorted(lanes))
            self._enabled_lanes = list(self._configured_lanes)
            if self._class_id:
                self._class_snapshot = snapshot
                self._assigned = self._assign_students(students)
            self._feedback = "机位已更新，请连接摄像头"
        elif name == "connect":
            if self._rows or self._pending or self._closing:
                raise ValueError("请先处理本组结果，再连接摄像头。")
            lanes = args["lanes"]
            selected = [int(row.get("station_id", i + 1)) - 1 for i, row in enumerate(lanes)]
            if (
                not 1 <= len(lanes) <= 4
                or len(set(selected)) != len(selected)
                or not set(selected) <= set(self._configured_lanes)
                or len({row["device_key"] for row in lanes}) != len(lanes)
            ):
                raise ValueError("请选择本模式支持的不同摄像头和机位。")
            self._enabled_lanes = sorted(selected)
            for lane in range(4):
                if lane not in selected:
                    self._send(lane, "disconnect")
            for lane, values in zip(selected, lanes):
                self._send(
                    lane,
                    "connect",
                    exercise="situp",
                    **{key: value for key, value in values.items() if key != "station_id"},
                )
            self._refresh_class(assign=True)
            self._feedback = "正在连接已启用的摄像头并加载模型"
            if args.get("speech_enabled", False):
                try:
                    self._ensure_speaker()
                except Exception as error:
                    self._error(f"语音预热失败，请检查音频输出：{redact(error)}")
        elif name == "disconnect":
            if self._rows or self._closing:
                raise ValueError("请先处理本组结果。")
            for lane in range(4):
                self._send(lane, "disconnect")
        elif name == "prepare":
            if self._rows or not self._can_prepare():
                raise ValueError("请等待本组机位画面和模型就绪，并检查班级待测名单。")
            students = self._assigned if self._class_id else args["students"]
            if not self._class_id:
                if len(students) == 4:
                    students = [students[lane] for lane in self._enabled_lanes]
                elif len(students) != len(self._enabled_lanes):
                    raise ValueError("请填写每个启用机位的学生信息，可留空使用匿名编号。")
                students = [
                    dict(student, station_id=str(lane + 1))
                    for lane, student in zip(self._enabled_lanes, students)
                ]
            rows = [
                dict(
                    row,
                    device_name=self.states[int(row["station_id"]) - 1].get(
                        "device_name", f"{row['station_id']}号机位"
                    ),
                )
                for row in students
            ]
            self._rows = self._records.create_group(
                rows,
                recording_enabled=args.get("recording_enabled", True),
                **({"class_id": self._class_id} if self._class_id else {}),
            )
            self._refresh_class()
            self._failed_prepare.clear()
            self._prep_at, self._start_at = self._clock(), None
            self._shared_started_at = None
            self._ended_at = None
            self._cancel_reason = ""
            self._phase, self._announced = "prep", False
            self._form_alerts = LaneFormSpeech()
            self._speech_error_reported = False
            self._bell_rang = False
            self._bell_error_reported = False
            self._feedback = "预备，听到“开始”后做动作"
            self._cues = None
            self._prompt_pending = False
            speech_error = False
            if args.get("speech_enabled", True):
                try:
                    self._ensure_speaker()
                    self._cues = TestSpeech(self._speaker)
                    self._prompt_pending = self._bell.busy
                    if not self._prompt_pending:
                        self._cues.event("prompt", "预备")
                except Exception as error:
                    speech_error = True
                    self._error(f"语音暂不可用，请按屏幕提示测试：{redact(error)}")
                    self._close_speaker()
            elif self._speaker is not None and self._speaker.busy:
                self._speaker.stop()
            for row in self._rows:
                lane = int(row["station_id"]) - 1
                self._send(
                    lane,
                    "prepare",
                    synchronised=True,
                    attempt_record=row,
                    speech_enabled=False,
                    recording_enabled=args.get("recording_enabled", True),
                    recording_dir=args.get("recording_dir"),
                )
            if speech_error:
                self._cancel("预备语音不可用，本组未开测；请检查音频后重新准备")
        elif name == "stop":
            self._stop("本组已结束，正在保存")
        elif name == "reset":
            if self._closing or self._reset_pending or self._next_pending:
                raise ValueError("正在保存或复位，请稍候。")
            if self._class_id and (
                self._phase == "saving"
                or (
                    self._phase == "running"
                    and self._start_at is not None
                    and self._clock() >= self._start_at + 60
                )
            ):
                raise ValueError("请等待本组保存完成，再进入下一组或安排重测。")
            if self._class_id and self._rows:
                snapshot = self._roster.get_class(self._class_id)
                assigned_ids = {row["student_id"] for row in self._assigned}
                if any(
                    row["student_id"] in assigned_ids and row["status"] == "completed"
                    for row in snapshot["students"]
                ):
                    raise ValueError("本组已有完成成绩，请点击下一组；需要重测时先复核并标记重测。")
            self._close_speaker()
            self._bell.close()
            if self._rows:
                self._reset_pending, self._reset_clearing = True, False
                self._stop("正在复位，保存本轮成绩和录像", review_reason="老师复位，本轮中断")
            else:
                self._start_at = self._prep_at = self._ended_at = None
                self._phase, self._feedback = "idle", "已复位，可以重新准备"
        elif name == "retry_save":
            for station in self.stations:
                station.command("retry_save")
            self._settle_unclaimed()
        elif name == "next":
            if self._reset_pending or not self._can_next():
                raise ValueError("请等待本组记录保存完成。")
            self._next_pending = True
            for lane in self._active_lanes:
                state = self.states[lane]
                if state.get("attempt"):
                    self._send(lane, "next")
        elif name == "shutdown":
            self._closing = True
            if self._rows and self._phase != "finished":
                self._stop("正在结束本组并保存")
        else:
            raise ValueError("不支持的同步测试操作。")
        self._publish(force=True)

    @property
    def _active_lanes(self) -> tuple[int, ...]:
        if self._rows:
            return tuple(int(row["station_id"]) - 1 for row in self._rows)
        if self._class_id:
            return tuple(int(row["station_id"]) - 1 for row in self._assigned)
        return tuple(self._enabled_lanes)

    def _row_index(self, lane: int) -> int:
        return next(i for i, row in enumerate(self._rows) if int(row["station_id"]) == lane + 1)

    def _assign_students(self, students: list[dict]) -> list[dict]:
        return [
            dict(row, station_id=str(lane + 1)) for lane, row in zip(self._enabled_lanes, students)
        ]

    def _require_class_idle(self) -> None:
        if self._rows or self._pending or self._closing or self._reset_pending:
            raise ValueError("请先保存并处理本组结果，再切换或导入班级。")

    def _select_class(self, class_id: str) -> None:
        if class_id:
            # Read and validate before replacing the current selection.
            snapshot = self._roster.get_class(class_id)
            students = self._roster.next_students(class_id)
            self._class_id, self._class_snapshot = class_id, snapshot
            self._assigned = self._assign_students(students)
            self._feedback = "本组名单已就绪，请核对学生后准备" if students else "全班测试已完成"
        else:
            self._class_id, self._class_snapshot, self._assigned = "", None, []
            self._feedback = "请填写学生信息"

    def _refresh_class(self, *, assign: bool = False, preserve_assignment: bool = False) -> None:
        if self._class_id:
            self._class_snapshot = self._roster.get_class(self._class_id)
            if assign:
                pending_ids = {
                    row["student_id"]
                    for row in self._class_snapshot["students"]
                    if row["status"] in {"waiting", "retake"}
                }
                if (
                    preserve_assignment
                    and self._assigned
                    and all(row["student_id"] in pending_ids for row in self._assigned)
                ):
                    return
                self._assigned = self._assign_students(self._roster.next_students(self._class_id))
                self._feedback = (
                    "下一组名单已就绪，请核对学生后准备" if self._assigned else "全班测试已完成"
                )

    def _clear_group(self, feedback: str) -> None:
        self._rows = []
        self._failed_prepare.clear()
        self._start_at = self._prep_at = self._ended_at = None
        self._shared_started_at = None
        self._prompt_pending = False
        self._phase, self._feedback = "idle", feedback
        self._cancel_reason = ""

    def _cancel(self, message: str) -> None:
        self._stop(message, review_reason=message)

    def _stop(self, message: str, *, review_reason: str = "") -> None:
        if not self._rows or self._phase in {"finished", "saving"}:
            return
        cutoff = self._clock()
        preparing = self._phase in {"prep", "waiting", "scheduled"}
        self._logger.info(
            "同步测试结束：原因=%s；阶段=%s；测试编号=%s；共同起点=%s；结束时刻=%.3f；"
            "待确认命令=%s；语音阶段=%s；语音忙碌=%s",
            redact(message),
            self._phase,
            [row["attempt_id"] for row in self._rows],
            self._start_at,
            cutoff,
            list(self._pending),
            self._cues._current_kind if self._cues else None,
            bool(self._speaker and self._speaker.busy),
        )
        if preparing and review_reason:
            self._cancel_reason = review_reason
        if self._start_at is not None and preparing:
            cutoff = min(cutoff, self._start_at - 0.001)
        self._phase, self._feedback = "saving", message
        self._prompt_pending = False
        if self._cues:
            self._cues.cancel_form()
            if preparing:
                self._cues.cancel_preparation()
        self._ended_at = cutoff
        for lane in self._active_lanes:
            self.stations[lane].command("stop", cutoff=cutoff, review_reason=review_reason)

    def _settle_unclaimed(self) -> None:
        if any(command == "prepare" for _, command in self._pending.values()):
            return
        for lane in self._failed_prepare:
            row = self._rows[self._row_index(lane)]
            if not self.states[lane].get("attempt"):
                self._rows[self._row_index(lane)] = self._records.finish(
                    row["attempt_id"],
                    count=None,
                    elapsed=0,
                    started=False,
                    end_reason="equipment_interrupted",
                    review_reasons=["同步准备失败，未开测"],
                    video_path=None,
                    video_error="未开始录像",
                    recording_enabled=row["recording_enabled"],
                )
        if self._ended_at is None:
            return
        for lane in self._child_closed & set(self._active_lanes):
            index = self._row_index(lane)
            row = self._records.get(self._rows[index]["attempt_id"])
            if row.get("finished_at"):
                self._rows[index] = row
                continue
            state = self.states[lane]
            started = self._start_at is not None and self._ended_at >= self._start_at
            self._rows[index] = self._records.finish(
                row["attempt_id"],
                count=(state.get("count") or row["count"] or 0) if started else None,
                elapsed=min(60, max(0, self._ended_at - self._start_at)) if started else 0,
                started=started,
                end_reason="completed"
                if started and self._ended_at >= self._start_at + 60
                else "early_stop",
                review_reasons=list(
                    dict.fromkeys(
                        row["review_reasons"] + state.get("reviews", []) + ["机位意外退出"]
                    )
                ),
                video_path=row["video_path"],
                video_error="机位意外退出，录像需复核" if row["recording_enabled"] else "",
                recording_enabled=row["recording_enabled"],
                shared_started_at=self._shared_started_at,
            )

    def _can_prepare(self) -> bool:
        return (
            bool(self._active_lanes)
            and not self._closing
            and not self._next_pending
            and not self._pending
            and not (self._child_closed & set(self._active_lanes))
            and all(
                self.states[lane].get("connected")
                and self.states[lane].get("model_ready")
                and not self.states[lane].get("attempt")
                for lane in self._active_lanes
            )
        )

    def _can_next(self) -> bool:
        return bool(
            self._rows
            and self._phase == "finished"
            and all(row.get("finished_at") for row in self._rows)
            and not self._next_pending
            and not self._pending
        )

    def _tick(self) -> None:
        now = self._clock()
        if self._bell.error and not self._bell_error_reported:
            self._bell_error_reported = True
            self._error(self._bell.error)
        if self._cues:
            self._cues.poll()
            if self._prompt_pending and not self._bell.busy:
                self._prompt_pending = False
                self._cues.event("prompt", "预备")
            if getattr(self._speaker, "failed", False) and self._phase in {
                "prep",
                "waiting",
                "scheduled",
            }:
                self._cancel("中文语音不可用，本组未开测；请检查音频后重新准备")
                self._close_speaker()
        if self._phase in {"prep", "waiting"}:
            self._feedback = "预备，正在确认本组机位同步计时"
            ready = all(
                row.get("observed_at") is not None
                and 0 <= now - row["observed_at"] <= 0.75
                and row.get("connected")
                and row.get("model_ready")
                and (row.get("attempt") or {}).get("attempt_id")
                == self._rows[self._row_index(lane)]["attempt_id"]
                for lane in self._active_lanes
                for row in [self.states[lane]]
            )
            if (
                ready
                and not self._pending
                and not self._prompt_pending
                and not (self._cues and self._cues.preparation_pending)
            ):
                # Only equipment acknowledgements gate the countdown;
                # an absent athlete must not delay the shared start.
                self._start_at = now + 5
                started_at = (
                    datetime.now().astimezone() + timedelta(seconds=self._start_at - now)
                ).isoformat(timespec="milliseconds")
                self._shared_started_at = started_at
                self._phase, self._feedback = "scheduled", "预备，听到“开始”后做动作"
                for lane in self._active_lanes:
                    self._send(
                        lane,
                        "arm_group",
                        start_at=self._start_at,
                        started_at=started_at,
                        require_ready=False,
                    )
                if self._cues:
                    self._cues.event("countdown", "5")
            if any(
                row.get("attempt") and row.get("phase") in {"saving", "finished", "error"}
                for row in (self.states[lane] for lane in self._active_lanes)
            ):
                self._cancel("准备期间机位异常，本组已取消")
        elif self._phase == "scheduled":
            if self._cues:
                self._cues.event("countdown", str(max(0, ceil(self._start_at - now))))
            armed = all(
                row.get("scheduled_start") == self._start_at
                and row.get("phase") not in {"saving", "finished", "error"}
                for row in (self.states[lane] for lane in self._active_lanes)
            )
            if now >= self._start_at - 0.3 and (not armed or self._pending):
                self._cancel("本组机位同步确认超时，本组已取消，请重新准备")
            elif now >= self._start_at - 0.1 and self._cues and self._cues.preparation_pending:
                self._cancel("倒数语音未能及时完成，本组未开测；请检查音频后重新准备")
            elif now >= self._start_at:
                self._phase, self._feedback = "running", "测试进行中"
                if self._cues:
                    self._cues.event("start", "开始")
        if self._phase == "running" and now >= self._start_at + 60 and not self._bell_rang:
            self._bell_rang = True
            self._ended_at = self._start_at + 60
            self._feedback = "时间到，请停止运动，正在保存"
            if self._cues:
                self._cues.cancel_form()
            try:
                self._bell.play()
            except Exception as error:
                self._error(f"结束钟声未能播放，请检查音频输出：{redact(error)}")
        if (
            self._phase == "running"
            and self._cues
            and now < self._start_at + 60
            and not self._closing
            and not self._reset_pending
        ):
            if getattr(self._speaker, "failed", False) and not self._speech_error_reported:
                self._speech_error_reported = True
                self._error("动作语音提示不可用，请查看各机位画面提示并检查音频输出。")
            warnings = []
            for lane in self._active_lanes:
                state = {} if lane in self._child_closed else self.states[lane]
                warning = state.get("form_warning")
                record = state.get("attempt") or {}
                if (
                    warning
                    and state.get("phase") == "running"
                    and record.get("attempt_id") == self._rows[self._row_index(lane)]["attempt_id"]
                    and self._start_at <= warning["captured_at"]
                    and 0 <= now - warning["captured_at"] <= 0.75
                ):
                    warnings.append(LaneWarning(lane, warning["episode"], warning["message"]))
            self._form_alerts.poll(warnings, self._cues, now)
        if self._rows and self._phase in {"running", "saving"}:
            self._settle_unclaimed()
            finished = True
            for lane in self._active_lanes:
                state = {} if lane in self._child_closed else self.states[lane]
                record = state.get("attempt")
                if (
                    record
                    and record.get("attempt_id") == self._rows[self._row_index(lane)]["attempt_id"]
                ):
                    self._rows[self._row_index(lane)] = dict(record)
                if (
                    not self._rows[self._row_index(lane)].get("finished_at")
                    or state.get("record_status") == "failed"
                ):
                    finished = False
            if finished:
                if self._ended_at is None:
                    self._ended_at = min(now, self._start_at + 60) if self._start_at else now
                was_finished = self._phase == "finished"
                self._phase, self._feedback = "finished", "本组结果已保存，请逐人确认或稍后复核"
                if self._cancel_reason:
                    self._feedback = f"{self._cancel_reason}；本组记录已保存"
                if not was_finished:
                    self._refresh_class()
        if (
            self._phase == "finished"
            and self._cues
            and not self._announced
            and not self._bell.busy
            and not self._reset_pending
        ):
            results = "，".join(
                f"{row['station_id']}号机位{'未开测' if row['count'] is None else str(row['count']) + '次'}"
                for i, row in enumerate(self._rows)
            )
            self._cues.event("finish", f"本组测试结束。{results}。")
            self._announced = True
        if self._reset_pending and self._phase == "finished" and self._can_next():
            if not self._reset_clearing:
                self._reset_clearing = True
                for lane, state in enumerate(self.states):
                    if state.get("attempt"):
                        self._send(lane, "next")
            elif not self._pending and all(not row.get("attempt") for row in self.states):
                self._clear_group("已复位，可以重新准备；原记录和录像已保留")
                self._refresh_class()
                self._reset_pending = self._reset_clearing = False
                self._emit("reset_completed", None)
        if self._next_pending and not self._pending:
            if all(not self.states[lane].get("attempt") for lane in self._active_lanes):
                self._clear_group("请填写下一组学生信息")
                self._refresh_class(assign=True)
                self._next_pending = False
        if self._closing and not self._children_closing:
            if any(row.get("record_status") == "failed" for row in self.states):
                self._closing = False
                self._emit("close_rejected", "成绩尚未保存，请重试保存后关闭。")
            elif (
                (not self._rows or (self._can_next() and not self._reset_pending))
                and not (self._cues and self._cues.result_pending)
                and not self._bell.busy
            ):
                self._children_closing = True
                for station in self.stations:
                    station.close()
        if self._children_closing and len(self._child_closed) == 4:
            self._closed = True

    def _publish(self, *, force: bool = False) -> None:
        now = self._clock()
        if not force and now - self._last_publish < 0.1:
            return
        self._last_publish = now
        display_at = self._ended_at if self._ended_at is not None else now
        remaining = (
            min(60, max(0, ceil(self._start_at + 60 - display_at))) if self._start_at else 60
        )
        if self._phase in {"prep", "waiting"}:
            remaining = 5
        elif self._phase == "scheduled":
            remaining = max(0, ceil(self._start_at - now))
        self._emit(
            "state",
            dict(
                phase=self._phase,
                feedback=self._feedback,
                lanes=[
                    dict(
                        row, active=lane in self._active_lanes, enabled=lane in self._enabled_lanes
                    )
                    for lane, row in enumerate(self.states)
                ],
                records=[dict(row) for row in self._rows],
                remaining=remaining,
                counting_down=self._phase == "scheduled",
                start_at=self._start_at,
                configured_lanes=list(self._configured_lanes),
                can_prepare=not self._rows and self._can_prepare(),
                can_next=self._can_next() and not self._reset_pending,
                resetting=self._reset_pending,
                changing_group=self._next_pending,
                has_group=bool(self._rows),
                closing=self._closing,
                connecting=any(command == "connect" for _, command in self._pending.values()),
                class_roster=self._class_snapshot,
                assigned_students=[dict(row) for row in self._assigned] if self._class_id else None,
            ),
        )
