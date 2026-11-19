"""Record compressed camera video independently of inference and preview."""

from datetime import datetime, timezone
import json
import logging
import multiprocessing
import os
from pathlib import Path
from queue import Empty, Full, Queue
import sys
from threading import Event, RLock, Thread
from time import monotonic
from uuid import uuid4

from sport_vision.common.diagnostics import exception_details, redact


def remux_stream(source, destination, stop, report, *, realtime=False):
    """Copy video packets; never decode, resample or encode the recording."""
    import av

    network = isinstance(source, str) and source.lower().startswith(("rtsp://", "rtsps://"))
    stats = {
        "packets": 0,
        "codec": None,
        "width": None,
        "height": None,
        "first_packet_received_at": None,
        "first_pts_seconds": None,
        "last_pts_seconds": None,
    }
    with av.open(
        str(source), options={"rtsp_transport": "tcp"} if network else {}, timeout=(3.0, 1.0)
    ) as incoming:
        if not incoming.streams.video:
            raise ValueError("视频源没有视频轨道。")
        stream = incoming.streams.video[0]
        stats.update(codec=stream.codec_context.name, width=stream.width, height=stream.height)
        with av.open(str(destination), "w", format="mp4") as outgoing:
            target = outgoing.add_stream_from_template(stream)
            base_dts = previous_dts = None
            pace_origin = monotonic()
            try:
                for packet in incoming.demux(stream):
                    if stop.is_set():
                        break
                    if packet.dts is None or packet.pts is None or packet.size == 0:
                        continue
                    if base_dts is None:
                        if not packet.is_keyframe:
                            continue
                        base_dts = packet.dts
                    if previous_dts is not None and packet.dts <= previous_dts:
                        raise ValueError("摄像头时间戳发生回退，录像已中断。")
                    previous_dts = packet.dts
                    packet.dts -= base_dts
                    packet.pts -= base_dts
                    if realtime and stop.wait(
                        max(0, pace_origin + float(packet.dts * packet.time_base) - monotonic())
                    ):
                        break
                    received_at = monotonic()
                    pts_seconds = float(packet.pts * packet.time_base)
                    if stats["packets"] == 0:
                        stats.update(
                            first_packet_received_at=received_at, first_pts_seconds=pts_seconds
                        )
                        report("started", dict(stats))
                    stats["last_pts_seconds"] = max(
                        pts_seconds, stats["last_pts_seconds"] or pts_seconds
                    )
                    packet.stream = target
                    outgoing.mux(packet)
                    stats["packets"] += 1
            except (av.error.ExitError, av.error.TimeoutError):
                if not stop.is_set():
                    raise
            if network and not stop.is_set():
                raise OSError("网络视频流意外结束。")
    if not stats["packets"]:
        raise OSError("本轮未收到可独立解码的关键帧，未生成有效录像。")
    return stats


def _record_process(source, path, stop, connection):
    try:
        stats = remux_stream(source, path, stop, lambda kind, data: connection.send((kind, data)))
        from sport_vision.media.situp_recording import AttemptVideo

        AttemptVideo._validate_video(Path(path))
        connection.send(("done", stats))
    except Exception as error:
        # Native errors can include the complete RTSP URL and credentials.
        connection.send(
            ("error", f"原始录像未完整保存（{type(error).__name__}），请检查摄像头连接和磁盘。")
        )
    finally:
        connection.close()


class StreamRecording:
    """Same lifecycle as AttemptVideo; writes only trigger recording, not pixels."""

    raw_stream = True
    STOP_TIMEOUT = 4.5

    def __init__(self, directory, source, *, _target=None):
        self.directory = Path(directory) if directory is not None else None
        self.source = source
        self.error = ""
        self.last_path = None
        self.last_saved_path = None
        self.timeline_path = None
        self._context = multiprocessing.get_context("spawn")
        self._target = _target or _record_process
        self._process = self._receiver = self._stop = self._journal = None
        self._finished = True
        self._complete = False
        self._last_note = None

    def set_fps(self, fps):
        pass  # Retain the camera's packet timestamps and frame rate.

    def _log(self, kind, **fields):
        if self._journal is not None:
            self._journal.write(json.dumps({"type": kind, **fields}, ensure_ascii=False) + "\n")
            self._journal.flush()

    def start(self, captured_at=None, label="situps"):
        if self.directory is None or not self._finished:
            return
        self._finished = False
        self._complete = False
        self.error = ""
        self.last_path = self.last_saved_path = self.timeline_path = None
        self._last_note = None
        try:
            self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            self.last_path = self.directory / f"{label}-{stamp}-{uuid4().hex[:8]}-original.mp4"
            descriptor = os.open(self.last_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            os.close(descriptor)
            self.timeline_path = self.last_path.with_suffix(".timeline.jsonl")
            descriptor = os.open(self.timeline_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            self._journal = os.fdopen(descriptor, "w", encoding="utf-8")
            self._log(
                "request",
                requested_at=monotonic(),
                captured_at=captured_at,
                wall_time=datetime.now(timezone.utc).isoformat(),
                alignment="receiver_monotonic_approximate",
                video=self.last_path.name,
                note="独立连接录制；接收时刻仅供近似定位，不代表相机曝光时刻。",
            )
            parent, child = self._context.Pipe(duplex=False)
            self._receiver = parent
            self._stop = self._context.Event()
            self._process = self._context.Process(
                target=self._target,
                args=(self.source, str(self.last_path), self._stop, child),
                daemon=True,
            )
            try:
                self._process.start()
            finally:
                child.close()
        except (OSError, ValueError, RuntimeError):
            self.error = "无法启动原始录像，请检查保存目录和系统资源。"

    def _poll(self):
        if self._receiver is None:
            return
        try:
            while self._receiver.poll():
                kind, data = self._receiver.recv()
                if kind == "error":
                    self.error = data
                elif kind == "done":
                    self._complete = True
                try:
                    self._log(kind, data=data)
                except OSError:
                    self.error = "录像时间记录写入失败，请检查磁盘。"
        except (EOFError, OSError):
            # Windows may report a closed child pipe as OSError, not EOFError.
            pass

    def write(self, frame, captured_at, label="situps"):
        self.start(captured_at, label)
        self._poll()

    def note(self, captured_at, lines, **fields):
        if self._finished:
            return
        self._poll()
        data = {
            "captured_at": captured_at,
            "observed_at": monotonic(),
            "lines": list(lines),
            **fields,
        }
        key = (data["captured_at"], bool(fields.get("final")))
        if key == self._last_note:
            return
        self._last_note = key
        try:
            self._log("observation", **data)
        except OSError:
            self.error = "录像时间记录写入失败，请检查磁盘。"

    def finish(self):
        if self._finished:
            return
        self._finished = True
        try:
            if self._stop is not None:
                self._stop.set()
            process = self._process
            if process is not None and process.pid is not None:
                process.join(timeout=self.STOP_TIMEOUT)
                if process.is_alive():
                    process.terminate()
                    process.join(timeout=0.5)
                    if process.is_alive():
                        process.kill()
                        process.join(timeout=0.5)
                    self.error = "原始录像收尾超时，已停止录像进程；文件可能不完整。"
            self._poll()
            if self._complete and not self.error:
                self.last_saved_path = self.last_path
            else:
                self.error = self.error or "原始录像进程未确认保存完成。"
            self._log("finished", error=self.error, saved=self.last_saved_path is not None)
        except OSError:
            self.error = "原始录像收尾失败，请检查磁盘和时间记录。"
            self.last_saved_path = None
        finally:
            if self._journal is not None:
                try:
                    self._journal.close()
                except OSError:
                    self.error = "录像时间记录关闭失败，请检查磁盘。"
                    self.last_saved_path = None
                self._journal = None
            if self._receiver is not None:
                self._receiver.close()
                self._receiver = None
            if self._process is not None and not self._process.is_alive():
                self._process.close()
                self._process = None
            try:
                if (
                    self.last_path is not None
                    and self.last_path.exists()
                    and self.last_path.stat().st_size == 0
                ):
                    self.last_path.unlink()
            except OSError:
                self.error = self.error or "空录像文件清理失败，请检查磁盘。"
                self.last_saved_path = None
        if self.last_saved_path is not None:
            print(f"原始录像已保存：{self.last_saved_path.resolve()}", flush=True)
        elif self.error:
            print(self.error, file=sys.stderr, flush=True)


class SharedStreamRecording:
    """Remux the CameraFeed's packets without blocking capture or inference."""

    raw_stream = True
    STOP_TIMEOUT = 5.0
    QUEUE_PACKETS = 512
    QUEUE_BYTES = 64 * 1024 * 1024

    def __init__(self, directory, camera):
        self.directory = Path(directory) if directory is not None else None
        self.camera = camera
        self.error = ""
        self.last_path = self.last_saved_path = self.timeline_path = None
        self._lock = RLock()
        self._journal_lock = RLock()
        self._journal = self._thread = self._unsubscribe = None
        self._finished = True
        self._complete = False
        self._accepting = False
        self._last_note = None
        self._stream_id = None
        self._base_dts_seconds = None
        self._failures = []
        self._reported_failures = self._journal_failures = 0
        self._last_packet = None

    def set_fps(self, fps):
        pass  # Packet timestamps retain the source frame rate.

    def _log(self, kind, **fields):
        with self._journal_lock:
            if self._journal is not None:
                self._journal.write(json.dumps({"type": kind, **fields}, ensure_ascii=False) + "\n")
                self._journal.flush()

    def _fail(self, message, *, stage="录像中断", source_error=None, error=None):
        with self._lock:
            # 取流回调仅收集内存信息；磁盘日志交给录像线程或收尾线程。
            try:
                if (not self.error or error is not None) and len(self._failures) < 8:
                    self._failures.append(
                        {
                            "stage": stage,
                            "error": redact(message),
                            "source_error": redact(source_error)
                            if source_error is not None
                            else None,
                            "details": exception_details(error) if error is not None else None,
                            "observed_at": monotonic(),
                            "wall_time": datetime.now(timezone.utc).isoformat(),
                            "video": redact(self.last_path) if self.last_path is not None else None,
                            "attempt_id": self.directory.name
                            if self.directory is not None
                            else None,
                            "stream_id": self._stream_id,
                            "queued_packets": self._queue.qsize(),
                            "queued_bytes": self._queued_bytes,
                            "last_packet": self._last_packet,
                        }
                    )
            except Exception:
                pass
            self.error = self.error or message
            self._accepting = False
            self._abort.set()

    def _report_failures(self, *, write_timeline=True):
        """尽力保留诊断；不能让日志故障改变录像保存和清理结果。"""
        with self._lock:
            pending = self._failures[self._reported_failures :]
            self._reported_failures = len(self._failures)
            timeline = self._failures[self._journal_failures :] if write_timeline else []
            if write_timeline:
                self._journal_failures = len(self._failures)
        for failure in pending:
            try:
                logging.getLogger("sport_vision.client").error(
                    "录像异常：%s", json.dumps(failure, ensure_ascii=False)
                )
            except Exception:
                pass
        for failure in timeline:
            try:
                self._log("diagnostic", **failure)
            except Exception:
                pass

    def start(self, captured_at=None, label="situps"):
        if self.directory is None or not self._finished:
            return
        if self._thread is not None and self._thread.is_alive():
            self.error = "上一轮录像仍在收尾，暂时无法开始新录像。"
            return
        self._finished = False
        self._complete = False
        self._accepting = True
        self.error = ""
        self.last_path = self.last_saved_path = self.timeline_path = None
        self._last_note = self._stream_id = self._base_dts_seconds = None
        self._failures = []
        self._reported_failures = self._journal_failures = 0
        self._last_packet = None
        self._queue = Queue(maxsize=self.QUEUE_PACKETS)
        self._queued_bytes = 0
        self._stop, self._abort = Event(), Event()
        self._thread = self._unsubscribe = None
        try:
            self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            self.last_path = self.directory / f"{label}-{stamp}-{uuid4().hex[:8]}-original.mp4"
            descriptor = os.open(self.last_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            os.close(descriptor)
            self.timeline_path = self.last_path.with_suffix(".timeline.jsonl")
            descriptor = os.open(self.timeline_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            self._journal = os.fdopen(descriptor, "w", encoding="utf-8")
            self._log(
                "request",
                requested_at=monotonic(),
                captured_at=captured_at,
                wall_time=datetime.now(timezone.utc).isoformat(),
                alignment="source_pts",
                video=self.last_path.name,
                note="与识别共享同一连接，按视频源时间戳对应；视频时间不等于相机曝光时刻。",
            )
            self._thread = Thread(target=self._record, name="shared-video-recorder", daemon=True)
            self._thread.start()
            self._unsubscribe = self.camera.subscribe_packets(self._receive, self._source_error)
        except Exception as error:
            self._fail(
                "无法启动共享码流录像，请检查摄像头连接、保存目录和系统资源。",
                stage="启动录像",
                error=error,
            )
            self._report_failures(write_timeline=False)

    def _source_error(self, message):
        # A subscription is failed permanently. A reconnected camera has a new
        # timeline and must start a new attempt, never append to this MP4.
        with self._lock:
            if self._accepting:
                self._fail(
                    "摄像头视频流已中断，本轮原始录像未完整保存，请重新测试。",
                    stage="摄像头码流中断",
                    source_error=message,
                )

    def _receive(self, info, packet):
        # The capture thread never touches disk, waits on a queue, or decodes.
        with self._lock:
            if not self._accepting:
                return
            self._last_packet = {
                "sequence": packet.sequence,
                "pts": packet.pts,
                "dts": packet.dts,
                "received_at": packet.received_at,
                "time_base": str(packet.time_base),
                "stream_id": info.token,
            }
            if self._stream_id is None:
                self._stream_id = info.token
            elif info.token != self._stream_id:
                self._fail("摄像头已重新连接，视频时间轴发生变化，本轮录像已中断，请重新测试。")
                return
            size = len(packet.data)
            if self._queued_bytes + size > self.QUEUE_BYTES:
                self._fail("原始录像写入跟不上摄像头，缓存已满，本轮录像未完整保存，请检查磁盘。")
                return
            try:
                self._queue.put_nowait((info, packet))
                self._queued_bytes += size
            except Full:
                self._fail("原始录像写入跟不上摄像头，缓存已满，本轮录像未完整保存，请检查磁盘。")

    def _record(self):
        import av

        outgoing = None
        target = None
        base_dts = previous_dts = previous_sequence = None
        packet_time_base = None
        count = 0
        first_pts = last_pts = None
        try:
            while not self._abort.is_set():
                try:
                    info, source = self._queue.get(timeout=0.05)
                except Empty:
                    if self._stop.is_set():
                        break
                    continue
                with self._lock:
                    self._queued_bytes -= len(source.data)
                if source.pts is None or source.dts is None or not source.data:
                    raise ValueError("视频包缺少有效时间戳。")
                if target is None:
                    if not source.is_keyframe:
                        continue
                    outgoing = av.open(str(self.last_path), "w", format="mp4")
                    target = outgoing.add_stream_from_template(info.template, opaque=True)
                    packet_time_base = source.time_base
                    base_dts = source.dts
                    self._base_dts_seconds = base_dts * packet_time_base
                    first_pts = source.pts
                    self._log(
                        "started",
                        alignment="source_pts",
                        stream_id=info.token,
                        source_pts=source.pts,
                        time_base=str(source.time_base),
                        source_base_dts=base_dts,
                        source_base_dts_seconds=float(self._base_dts_seconds),
                        first_video_pts_seconds=float((source.pts - base_dts) * source.time_base),
                        received_at=source.received_at,
                        sequence=source.sequence,
                        codec=info.codec,
                        width=info.width,
                        height=info.height,
                        rate=str(info.rate) if info.rate is not None else None,
                    )
                if source.time_base != packet_time_base:
                    raise ValueError("视频包时间基准发生变化。")
                if previous_dts is not None and source.dts <= previous_dts:
                    raise ValueError("视频包解码时间发生回退。")
                if previous_sequence is not None and source.sequence != previous_sequence + 1:
                    raise ValueError("原始录像收到的视频包不连续。")
                # Packet metadata is mutable in PyAV; each consumer owns its
                # own packet so muxing cannot alter the decoder's timestamps.
                packet = av.Packet(source.data)
                packet.pts = source.pts - base_dts
                packet.dts = source.dts - base_dts
                packet.time_base = source.time_base
                packet.duration = source.duration
                packet.is_keyframe = source.is_keyframe
                packet.stream = target
                outgoing.mux(packet)
                previous_dts, previous_sequence = source.dts, source.sequence
                last_pts = max(last_pts if last_pts is not None else source.pts, source.pts)
                count += 1
            if outgoing is not None:
                outgoing.close()
                outgoing = None
            if self._abort.is_set():
                return
            if not count:
                self._fail("本轮未收到可独立解码的关键帧，未生成有效录像。")
                return
            from sport_vision.media.situp_recording import AttemptVideo

            AttemptVideo._validate_video(self.last_path)
            self._log(
                "done",
                alignment="source_pts",
                stream_id=self._stream_id,
                packets=count,
                first_source_pts=first_pts,
                last_source_pts=last_pts,
                time_base=str(packet_time_base),
                source_base_dts=base_dts,
                source_base_dts_seconds=float(self._base_dts_seconds),
            )
            self._complete = True
        except Exception as error:
            self._fail(
                f"原始录像未完整保存（{type(error).__name__}），请检查摄像头连接和磁盘。",
                stage="写入或校验录像",
                error=error,
            )
        finally:
            if outgoing is not None:
                try:
                    outgoing.close()
                except Exception as error:
                    self._fail("原始录像文件关闭失败，请检查磁盘。", stage="关闭录像", error=error)
            self._report_failures()
            # A timed-out disk writer owns its remaining resources. finish()
            # must not wait again on a journal lock or close an in-use file.
            if self._finished and self._abort.is_set():
                try:
                    self._log("finished", error=self.error, saved=False)
                except OSError:
                    pass
                self._close_journal()

    def write(self, frame, captured_at, label="situps"):
        self.start(captured_at, label)

    def note(self, captured_at, lines, *, frame=None, **fields):
        if self._finished:
            return
        source_pts = getattr(frame, "source_pts", fields.pop("source_pts", None))
        time_base = getattr(frame, "time_base", fields.pop("time_base", None))
        stream_id = getattr(frame, "stream_id", fields.pop("stream_id", None))
        final = bool(fields.get("final"))
        key = (captured_at, source_pts, stream_id, final)
        if key == self._last_note:
            return
        self._last_note = key
        data = {
            "captured_at": captured_at,
            "observed_at": monotonic(),
            "lines": list(lines),
            **fields,
        }
        # A timeout, finish key, or other final event has no corresponding
        # source frame, even if the caller still holds the last camera frame.
        is_frame = (
            not final and source_pts is not None and time_base is not None and stream_id is not None
        )
        if is_frame:
            from fractions import Fraction

            time_base = Fraction(time_base)
            base = self._base_dts_seconds if stream_id == self._stream_id else None
            data.update(
                alignment="source_pts",
                stream_id=stream_id,
                source_pts=source_pts,
                time_base=str(time_base),
                received_at=getattr(frame, "received_at", None),
                sequence=getattr(frame, "sequence", None),
                source_base_dts=int(base / time_base) if base is not None else None,
                source_base_dts_seconds=float(base) if base is not None else None,
                video_pts_seconds=float(source_pts * time_base - base)
                if base is not None
                else None,
            )
        else:
            data.update(alignment="event_monotonic")
        try:
            self._log("observation" if is_frame else "event", **data)
        except (OSError, ValueError, TypeError) as error:
            self._fail("录像时间记录写入失败，请检查磁盘。", stage="写入时间记录", error=error)

    def _close_journal(self):
        with self._journal_lock:
            if self._journal is not None:
                try:
                    self._journal.close()
                except OSError as error:
                    self._fail(
                        "录像时间记录关闭失败，请检查磁盘。", stage="关闭时间记录", error=error
                    )
                    self.error = "录像时间记录关闭失败，请检查磁盘。"
                    self.last_saved_path = None
                self._journal = None

    def finish(self):
        if self._finished:
            return
        self._finished = True
        with self._lock:
            self._accepting = False
        self._stop.set()
        try:
            if self._unsubscribe is not None:
                self._unsubscribe()
                self._unsubscribe = None
            if self._thread is not None:
                self._thread.join(timeout=self.STOP_TIMEOUT)
                if self._thread.is_alive():
                    self._fail("原始录像收尾超时，文件可能不完整，请检查磁盘。")
            writer_alive = self._thread is not None and self._thread.is_alive()
            self._report_failures(write_timeline=not writer_alive)
            if self._complete and not self.error:
                self.last_saved_path = self.last_path
            else:
                self.error = self.error or "原始录像未确认保存完成。"
            if self._thread is None or not self._thread.is_alive():
                self._log("finished", error=self.error, saved=self.last_saved_path is not None)
        except Exception as error:
            self._fail("原始录像收尾失败，请检查磁盘和时间记录。", stage="录像收尾", error=error)
            self.last_saved_path = None
        finally:
            if self._thread is None or not self._thread.is_alive():
                self._close_journal()
                try:
                    if (
                        self.last_path is not None
                        and self.last_path.exists()
                        and self.last_path.stat().st_size == 0
                    ):
                        self.last_path.unlink()
                except OSError as error:
                    self._fail("空录像文件清理失败，请检查磁盘。", stage="清理空录像", error=error)
                    self.error = self.error or "空录像文件清理失败，请检查磁盘。"
                    self.last_saved_path = None
            self._report_failures(write_timeline=False)
        if self.last_saved_path is not None:
            print(f"原始录像已保存：{self.last_saved_path.resolve()}", flush=True)
        elif self.error:
            print(self.error, file=sys.stderr, flush=True)


def camera_recording(directory, source=None, camera=None):
    from sport_vision.camera.camera_source import resolve_camera_source
    from sport_vision.media.situp_recording import AsyncAttemptVideo

    if directory is not None and isinstance(source, str):
        resolve_camera_source(source)
        if camera is None:
            raise ValueError("网络摄像头录像必须使用已连接的共享视频源。")
        return SharedStreamRecording(directory, camera)
    return AsyncAttemptVideo(directory)
