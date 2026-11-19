"""独立的长时间录像测试；持续取流、分段保存与断流恢复均在后台运行。"""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
import logging
from math import isfinite
import os
from pathlib import Path
from queue import Empty, Queue
import shutil
from tempfile import mkstemp
from threading import Event, Thread
from time import monotonic
from typing import Any
from uuid import uuid4

from sport_vision.camera.camera_feed import CameraFeed
from sport_vision.camera.camera_frames import received_time, stream_identity
from sport_vision.camera.camera_source import camera_label, resolve_camera_source
from sport_vision.common.diagnostics import exception_details, redact
from sport_vision.common.awake import keep_system_awake
from sport_vision.media.stream_recording import camera_recording


def _wall_time() -> str:
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="milliseconds")


def _safe(value):
    if isinstance(value, dict):
        return {str(key): _safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(item) for item in value]
    return redact(value) if isinstance(value, (str, Path)) else value


def _load_factory(video, *, data_dir):
    from sport_vision.application.recording_test_load import ReplayInferenceLoad

    return ReplayInferenceLoad(video, data_dir=data_dir)


def _formal_factory(video, *, data_dir, output_dir, camera_provider, camera_source):
    from sport_vision.application.recording_test_formal import FormalPressureLoad

    return FormalPressureLoad(
        video,
        data_dir=data_dir,
        output_dir=output_dir,
        camera_provider=camera_provider,
        camera_source=camera_source,
    )


@dataclass
class RecordingTestServices:
    """设备和时钟边界；自动测试无需连接现场摄像头。"""

    clock: Callable[[], float] = monotonic
    feed: Callable[..., Any] = CameraFeed
    recorder: Callable[..., Any] = camera_recording
    disk_usage: Callable[..., Any] = shutil.disk_usage
    load_factory: Callable[..., Any] = _load_factory
    awake_factory: Callable[..., Any] = keep_system_awake
    formal_factory: Callable[..., Any] = _formal_factory


class RecordingTestController:
    """独立录像与可选素材推理，正式压力轮次使用隔离记录库。"""

    MIN_FREE_BYTES = 1024**3
    HEARTBEAT_SECONDS = 5.0
    RETIRE_TIMEOUT = 10.0
    FINISH_TIMEOUT = 7.0

    def __init__(self, on_event, data_dir: Path, *, services=None, start_thread=True):
        self.data_dir = Path(data_dir)
        self._emit = on_event
        self._services = services or RecordingTestServices()
        self._clock = self._services.clock
        self._commands = Queue()
        self._wake = Event()
        self._thread = Thread(target=self._run, name="长时间录像测试", daemon=True)
        self._logger = logging.getLogger("sport_vision.client")
        self._feed = self._retired_feed = self._recorder = None
        self._pending_finishes = []
        self._load = self._power_guard = None
        self._inference = {"enabled": False}
        self._system_awake = False
        self._shutdown_requested = False
        self._cleanup_was_pending = None
        self._last_cleanup_publish = float("-inf")
        self._journal = None
        self._output_dir = None
        self._running = self._closed = False
        self._phase, self._feedback = "idle", "请选择摄像头后开始录像"
        self._source = None
        self._replay_only = False
        self._formal_flow = False
        self._camera_connected = False
        self._device_name = ""
        self._segment_seconds = 600.0
        self._started = self._connected_at = self._clock()
        self._stopped_elapsed = 0.0
        self._last_preview = self._last_usb_write = self._last_heartbeat = float("-inf")
        self._last_inference_preview = float("-inf")
        self._segment_started = 0.0
        self._retired_at = 0.0
        self._stream_id = None
        self._outage = False
        self._disconnects = self._reconnects = self._saved_segments = self._failed_segments = 0
        self._segment_index = 0
        self._segments = []
        self._opened_at = self._finished_at = None
        self._disk_free = None
        if start_thread:
            self._thread.start()

    @property
    def is_alive(self):
        return self._thread.is_alive()

    def command(self, name, **kwargs):
        if not self._closed:
            self._commands.put((name, kwargs))
            self._wake.set()

    def close(self):
        self.command("shutdown")

    def _state(self):
        return {
            "phase": self._phase,
            "feedback": self._feedback,
            "running": self._running,
            "replay_only": self._replay_only,
            "formal_flow": self._formal_flow,
            "camera_connected": self._camera_connected,
            "elapsed": max(0.0, self._clock() - self._started)
            if self._running
            else self._stopped_elapsed,
            "disconnects": self._disconnects,
            "reconnects": self._reconnects,
            "saved_segments": self._saved_segments,
            "failed_segments": self._failed_segments,
            "output_dir": str(self._output_dir or ""),
            "current_video": str(getattr(self._recorder, "last_path", None) or ""),
            "disk_free_bytes": self._disk_free,
            "inference": self._inference,
            "system_awake": self._system_awake,
            "cleanup_pending": not self._running and self._cleanup_pending(),
        }

    def _publish(self):
        self._emit("state", self._state())

    def _snapshot(self):
        snapshot = getattr(self._feed, "diagnostic_snapshot", None)
        if snapshot is None:
            return {}
        try:
            return _safe(snapshot())
        except Exception as error:
            return {"diagnostic_error": exception_details(error)}

    def _event(self, kind, **fields):
        event = _safe({"type": kind, "wall_time": _wall_time(), **fields})
        if self._journal is not None:
            self._journal.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
            self._journal.flush()
        self._logger.info("录像测试事件：%s", json.dumps(event, ensure_ascii=False, default=str))

    def _summary(self):
        if self._output_dir is None:
            return
        data = _safe(
            {
                **self._state(),
                "opened_at": self._opened_at,
                "finished_at": self._finished_at,
                "heartbeat_at": _wall_time(),
                "device_name": self._device_name,
                "camera": "本地录像回放" if self._replay_only else camera_label(self._source),
                "segment_seconds": self._segment_seconds,
                "segments": self._segments,
            }
        )
        descriptor, name = mkstemp(prefix=".summary-", suffix=".tmp", dir=self._output_dir)
        temporary = Path(name)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as output:
                json.dump(data, output, ensure_ascii=False, indent=2, default=str)
                output.write("\n")
                output.flush()
                os.fsync(output.fileno())
            os.replace(temporary, self._output_dir / "summary.json")
        finally:
            temporary.unlink(missing_ok=True)

    def _run(self):
        self._publish()
        try:
            while not self._closed:
                try:
                    while True:
                        name, arguments = self._commands.get_nowait()
                        try:
                            self._dispatch(name, arguments)
                        except Exception as error:
                            self._handle_error(error)
                        if self._closed:
                            break
                except Empty:
                    pass
                if not self._closed:
                    try:
                        self._tick()
                    except Exception as error:
                        self._handle_error(error)
                    self._wake.wait(0.02)
                    self._wake.clear()
        finally:
            try:
                self._stop()
            finally:
                self._closed = True
                self._phase = "closed"
                self._publish()
                self._emit("closed", None)

    def _dispatch(self, name, arguments):
        if name == "start":
            self._start(**arguments)
        elif name in ("stop", "shutdown"):
            self._stop()
            if name == "shutdown":
                self._shutdown_requested = True
                self._closed = not self._cleanup_pending()
        else:
            raise ValueError("不支持的录像测试操作。")

    def _handle_error(self, error):
        self._logger.error("录像测试异常\n%s", exception_details(error))
        message = redact(error)
        try:
            self._event("error", error=message, details=exception_details(error))
        except Exception:
            pass
        try:
            self._stop(error=message)
        except Exception as cleanup_error:
            self._logger.error("录像测试清理异常\n%s", exception_details(cleanup_error))
            self._running = False
            self._phase, self._feedback = "error", message
            self._publish()

    def _start(
        self,
        source=None,
        directory=None,
        segment_seconds=600,
        device_name="",
        inference_enabled=False,
        inference_video=None,
        replay_only=False,
        formal_flow=False,
    ):
        if self._running:
            raise ValueError("录像测试已经开始，请先停止并保存。")
        if self._pending_writers():
            raise ValueError("上一段录像仍在收尾，请稍后重试。")
        if self._retired_feed is not None and self._feed_alive(self._retired_feed):
            raise ValueError("上一条摄像头连接仍在关闭，请稍后重试。")
        if self._load is not None and self._load.is_alive:
            raise ValueError("上一次模型进程仍在退出，请稍后重试。")
        if formal_flow and replay_only:
            raise ValueError("现场流程压力测试需要同时连接摄像头，请选择摄像头来源。")
        source = None if replay_only else resolve_camera_source(source)
        if not isfinite(segment_seconds) or segment_seconds <= 0:
            raise ValueError("每段录像时长必须是正数。")
        root = Path(directory or self.data_dir / "recording-tests").expanduser().resolve()
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._source, self._device_name = source, redact(device_name)
        self._replay_only = bool(replay_only)
        self._formal_flow = bool(formal_flow)
        inference_enabled = inference_enabled or self._replay_only or self._formal_flow
        self._segment_seconds = float(segment_seconds)
        self._disk_free = self._services.disk_usage(root).free
        if self._disk_free < self.MIN_FREE_BYTES:
            raise OSError("可用空间不足 1 GB，请更换录像目录或释放空间后再开始。")
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self._output_dir = root / f"recording-test-{stamp}-{uuid4().hex[:8]}"
        self._output_dir.mkdir(mode=0o700)
        self._journal = (self._output_dir / "events.jsonl").open("x", encoding="utf-8")
        self._started = self._clock()
        self._stopped_elapsed = 0.0
        self._last_preview = self._last_usb_write = self._last_heartbeat = float("-inf")
        self._last_inference_preview = float("-inf")
        self._camera_connected = False
        self._stream_id = None
        self._outage = False
        self._disconnects = self._reconnects = self._saved_segments = self._failed_segments = 0
        self._segment_index = 0
        self._segments = []
        self._opened_at, self._finished_at = _wall_time(), None
        self._load = None
        self._inference = {"enabled": bool(inference_enabled)}
        self._shutdown_requested = False
        self._running = True
        self._phase, self._feedback = (
            ("running", "正在加载回放推理模型")
            if self._replay_only
            else ("connecting", "正在连接摄像头")
        )
        self._power_guard = self._services.awake_factory()
        self._system_awake = bool(self._power_guard.__enter__())
        if inference_enabled:
            if self._formal_flow:
                self._load = self._services.formal_factory(
                    inference_video,
                    data_dir=self.data_dir,
                    output_dir=self._output_dir,
                    camera_provider=lambda: self._feed,
                    camera_source=self._source,
                )
            else:
                self._load = self._services.load_factory(inference_video, data_dir=self.data_dir)
            self._load.start()
            self._inference = {"enabled": True, **_safe(self._load.poll())}
        self._event(
            "started",
            camera="本地录像回放" if self._replay_only else camera_label(source),
            segment_seconds=self._segment_seconds,
        )
        self._summary()
        if not self._replay_only:
            self._open_feed()
        self._publish()

    def _open_feed(self):
        feed = self._services.feed(self._source, retry=True)
        try:
            feed.__enter__()
        except Exception:
            self._feed = None
            raise
        self._feed = feed
        self._connected_at = self._clock()

    @staticmethod
    def _feed_alive(feed):
        thread = getattr(feed, "_thread", None)
        return thread is not None and thread.is_alive()

    def _retire_feed(self):
        self._camera_connected = False
        feed, self._feed = self._feed, None
        if feed is not None:
            try:
                feed.__exit__(None, None, None)
            finally:
                if self._feed_alive(feed):
                    self._retired_feed, self._retired_at = feed, self._clock()

    def _new_recorder(self):
        self._segment_index += 1
        directory = self._output_dir / f"segment-{self._segment_index:06d}"
        recorder = self._services.recorder(directory, source=self._source, camera=self._feed)
        try:
            if getattr(recorder, "raw_stream", False):
                recorder.start(self._clock(), "recording-test")
            else:
                recorder.set_fps(20)
            if recorder.error:
                raise OSError(redact(recorder.error))
        except Exception:
            try:
                self._finish_segment(recorder, "启动录像失败", interrupted=True)
            except Exception:
                pass
            raise
        return recorder

    def _finish_segment(self, recorder, reason, *, interrupted=False):
        if recorder is None:
            return
        done = Event()
        errors = []

        def finish():
            try:
                recorder.finish()
            except Exception as error:
                errors.append(exception_details(error))
            finally:
                done.set()

        thread = Thread(target=finish, name="录像测试分段收尾", daemon=True)
        thread.start()
        self._pending_finishes.append((thread, recorder))
        completed = done.wait(self.FINISH_TIMEOUT)
        if not completed:
            error = "录像收尾超过等待时间，测试已停止，请检查磁盘和设备负载。"
        else:
            error = redact(recorder.error or (errors[0] if errors else ""))
            writer = getattr(recorder, "_thread", None)
            if writer is not None and writer.is_alive():
                error = error or "录像写入线程未退出，测试已停止。"
        path = getattr(recorder, "last_saved_path", None)
        saved = bool(path) and not error and not interrupted
        self._saved_segments += int(saved)
        self._failed_segments += int(not saved)
        segment = _safe(
            {
                "video_path": str(path or getattr(recorder, "last_path", None) or ""),
                "saved": saved,
                "error": error or (reason if interrupted else ""),
                "reason": reason,
                "finished_at": _wall_time(),
            }
        )
        self._segments.append(segment)
        self._event("segment_finished", **segment)
        writer = getattr(recorder, "_thread", None)
        if not completed or (writer is not None and writer.is_alive()):
            raise OSError(error)
        if error and not interrupted:
            source_failed = "摄像头视频流已中断" in error or "摄像头已重新连接" in error
            if reason != "正常分段" or not source_failed:
                raise OSError(error)

    def _mark_outage(self, message):
        self._camera_connected = False
        if self._outage:
            return
        self._outage = True
        self._disconnects += 1
        self._event("disconnected", error=redact(message), camera=self._snapshot())
        recorder, self._recorder = self._recorder, None
        self._finish_segment(recorder, message, interrupted=True)
        self._phase, self._feedback = "connecting", "录像已中断，正在重新连接"
        self._summary()
        self._publish()

    def _publish_inference_preview(self, now):
        """推理预览独立于相机接收及故障重连，不改变用于录像的原始画面。"""
        interval = 1 / 30 if self._formal_flow else 0.2
        if self._load is None or now - self._last_inference_preview < interval:
            return
        if self._formal_flow:
            frame = self._load.take_display_frame()
            if frame is not None:
                self._emit("inference_frame", frame)
                self._last_inference_preview = now
            return
        take = getattr(self._load, "take_preview", None)
        preview = take() if take is not None else None
        if preview is None:
            return
        from sport_vision.common.overlay import draw_overlay

        frame, poses = preview
        frame = frame.copy()
        for landmarks in poses or []:
            draw_overlay(frame, landmarks, [])
        draw_overlay(
            frame,
            None,
            [
                f"素材 {self._inference.get('video_index', 1)}/{self._inference.get('video_count', 1)} · 已循环 {self._inference.get('loops', 0)} 轮"
            ],
        )
        self._emit("frame" if self._replay_only else "inference_frame", frame)
        self._last_inference_preview = now

    def _tick(self):
        if not self._running:
            pending = self._cleanup_pending()
            if pending != self._cleanup_was_pending or (
                pending and self._clock() - self._last_cleanup_publish >= 1
            ):
                self._cleanup_was_pending = pending
                self._last_cleanup_publish = self._clock()
                self._summary()
                self._publish()
            if self._shutdown_requested and not pending:
                self._closed = True
            return
        now = self._clock()
        if self._load is not None:
            self._inference = {"enabled": True, **_safe(self._load.poll())}
            if self._inference.get("error"):
                self._stop(error="模型压力测试已中断：" + str(self._inference["error"]))
                return
            self._publish_inference_preview(now)
        if now - self._last_heartbeat >= self.HEARTBEAT_SECONDS:
            self._disk_free = self._services.disk_usage(self._output_dir).free
            if self._disk_free < self.MIN_FREE_BYTES:
                self._stop(error="可用空间不足 1 GB，已停止录像并保留文件。")
                return
            self._last_heartbeat = now
            self._event("heartbeat", **self._state(), camera=self._snapshot())
            self._summary()
            if self._journal is not None:
                os.fsync(self._journal.fileno())
            self._publish()
        if self._replay_only:
            self._phase = "running"
            self._feedback = (
                "正在循环回放并推理" if self._inference.get("ready") else "正在加载回放推理模型"
            )
            return
        if self._retired_feed is not None:
            if self._feed_alive(self._retired_feed):
                if now - self._retired_at > self.RETIRE_TIMEOUT:
                    self._stop(error="摄像头连接关闭超时，已停止测试，请检查设备后重新连接。")
                return
            self._retired_feed = None
        if self._feed is None:
            self._open_feed()
            return
        latest = self._feed.latest
        fault = self._feed.error
        age = now - received_time(latest, self._connected_at)
        receive_fps = getattr(self._feed, "receive_fps", 0)
        fresh = latest is not None and (age <= 3 or (type(self._source) is int and receive_fps > 0))
        self._camera_connected = bool(fresh and not fault)
        if fault:
            self._mark_outage(fault)
            if "（401）" in fault or "（403）" in fault:
                self._stop(error=fault)
            elif getattr(self._feed, "_thread", None) is not None and not self._feed_alive(
                self._feed
            ):
                self._retire_feed()
            return
        if not fresh:
            if age > (5 if latest is None else 3):
                self._mark_outage("摄像头画面读取超时，请检查设备和网络。")
                self._retire_feed()
            return
        token = stream_identity(latest)
        if self._stream_id is not None and token != self._stream_id and not self._outage:
            self._mark_outage("摄像头连接已改变，上一段录像已中断。")
        if self._recorder is not None and self._recorder.error:
            recorder_error = self._recorder.error
            self._mark_outage(recorder_error)
            if "摄像头视频流已中断" in recorder_error or "摄像头已重新连接" in recorder_error:
                self._retire_feed()
                return
            # A healthy camera with a failed writer must not enter an endless retry loop.
            self._stop(error="录像写入失败，已停止测试，请检查磁盘和设备负载。")
            return
        if self._recorder is None:
            if self._outage:
                self._reconnects += 1
                self._event("reconnected", camera=self._snapshot())
                self._outage = False
            self._stream_id = token
            self._recorder = self._new_recorder()
            self._camera_connected = True
            self._segment_started = now
            self._phase, self._feedback = "recording", "正在持续录像"
            self._event("segment_started", index=self._segment_index, camera=self._snapshot())
            self._publish()
        elif now - self._segment_started >= self._segment_seconds:
            previous = self._recorder
            # The next raw subscription starts before the previous MP4 is finalized.
            self._recorder = self._new_recorder()
            self._segment_started = now
            self._finish_segment(previous, "正常分段")
            self._event("segment_started", index=self._segment_index, camera=self._snapshot())
            self._summary()
            self._publish()
        if not getattr(self._recorder, "raw_stream", False) and now - self._last_usb_write >= 0.05:
            self._recorder.write(latest[1], now, "recording-test")
            self._last_usb_write = now
        if now - self._last_preview >= 0.2:
            self._emit("frame", latest[1])
            self._last_preview = now

    @staticmethod
    def _writer_alive(thread, recorder):
        writer = getattr(recorder, "_thread", None)
        return thread.is_alive() or (writer is not None and writer.is_alive())

    def _pending_writers(self):
        # A timed-out finish call can return before its native writer exits.
        # Retain both owners, including earlier segments, until all have stopped.
        self._pending_finishes = [
            (thread, recorder)
            for thread, recorder in self._pending_finishes
            if self._writer_alive(thread, recorder)
        ]
        return bool(self._pending_finishes)

    def _cleanup_pending(self):
        return bool(
            (self._load is not None and self._load.is_alive)
            or self._pending_writers()
            or (self._retired_feed is not None and self._feed_alive(self._retired_feed))
        )

    def _close_load(self):
        if self._load is None:
            return
        self._load.close()
        self._inference = {"enabled": True, **_safe(self._load.poll())}
        if self._inference.get("error"):
            raise RuntimeError(str(self._inference["error"]))
        if self._load.is_alive:
            raise RuntimeError("模型进程仍在退出，请等待清理完成后再开始。")

    def _release_awake(self):
        guard, self._power_guard = self._power_guard, None
        self._system_awake = False
        if guard is not None:
            guard.__exit__(None, None, None)

    def _stop(self, *, error=""):
        if not self._running:
            if error:
                self._phase, self._feedback = "error", redact(error)
                self._publish()
            return
        self._camera_connected = False
        self._phase, self._feedback = "saving", "正在停止并保存录像"
        self._publish()
        # 正式轮次先保存，再关闭其共享的摄像头连接，避免停止操作制造断流。
        if self._formal_flow:
            try:
                self._close_load()
            except Exception as cleanup_error:
                error = error or redact(cleanup_error)
                self._logger.error("正式压力轮次收尾异常\n%s", exception_details(cleanup_error))
        recorder, self._recorder = self._recorder, None
        try:
            self._finish_segment(recorder, "停止录像")
        except Exception as finish_error:
            error = error or redact(finish_error)
        finally:
            cleanups = (
                (self._retire_feed, self._release_awake)
                if self._formal_flow
                else (self._retire_feed, self._close_load, self._release_awake)
            )
            for cleanup in cleanups:
                try:
                    cleanup()
                except Exception as cleanup_error:
                    error = error or redact(cleanup_error)
                    self._logger.error("录像测试资源清理异常\n%s", exception_details(cleanup_error))
            self._running = False
            self._stopped_elapsed = max(0.0, self._clock() - self._started)
            self._finished_at = _wall_time()
            self._phase = "error" if error else "finished"
            self._feedback = (
                redact(error)
                if error
                else (
                    "回放推理已停止，运行记录已保存"
                    if self._replay_only
                    else "录像测试已停止，文件已保存"
                )
            )
            try:
                self._event("stopped", error=redact(error), **self._state())
                self._summary()
            finally:
                if self._journal is not None:
                    self._journal.close()
                    self._journal = None
                self._publish()
