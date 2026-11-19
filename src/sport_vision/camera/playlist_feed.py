"""本地素材按源时间戳持续送帧，消费者变慢不改变播放时钟。"""

from collections.abc import Callable, Sequence
import logging
from math import isfinite
from pathlib import Path
from threading import Event, RLock, Thread
from time import monotonic
from uuid import uuid4

import av

from sport_vision.camera.camera_frames import CameraFrame, received_time
from sport_vision.common.diagnostics import exception_details, redact
from sport_vision.common.frame_rate import FrameRate


class VideoPlaylistFeed:
    """最多保留一张最新画面；解码赶不上实时进度时跳过已经过期的画面。"""

    STOP_SECONDS = 1.0

    def __init__(
        self,
        playlist: Sequence[Path],
        *,
        clock: Callable[[], float] = monotonic,
        open_video: Callable = av.open,
    ):
        if not playlist:
            raise ValueError("请至少选择一段本地录像作为实时输入素材。")
        self.playlist = []
        for value in playlist:
            if "://" in str(value) or str(value).lower().startswith(
                ("http:", "https:", "rtsp:", "rtsps:", "file:")
            ):
                raise ValueError("实时素材输入只接受本地录像文件，不支持网络地址。")
            self.playlist.append(Path(value).expanduser().resolve())
        self.latest = None
        self.error = ""
        self.fps = 25.0
        self.decoder_backend = "software_decode"
        self._clock, self._open_video = clock, open_video
        self._stop = Event()
        self._wait = self._stop.wait
        self._lock = RLock()
        self._receive_rate = FrameRate()
        self._thread = Thread(target=self._run, name="现场压力测试实时素材源", daemon=True)
        self._started = False
        self._next_clip_at = None
        self._state = dict(
            source_frames=0,
            source_emitted=0,
            source_skipped=0,
            loops=0,
            video_index=0,
            video_count=len(self.playlist),
            video="",
            videos=[redact(path) for path in self.playlist],
            source_fps=self.fps,
            stream_id=uuid4().hex,
            sequence=0,
            last_source_pts=None,
            time_base=None,
            running=False,
            last_source_error="",
        )

    @property
    def is_alive(self):
        return self._thread.is_alive()

    @property
    def receive_fps(self):
        return self._receive_rate.value(self._clock()) if not self.error else 0.0

    @property
    def stats(self):
        with self._lock:
            result = {**self._state, "error": self.error}
            result["videos"] = list(self._state["videos"])
        result["receive_fps"] = self.receive_fps
        return result

    def diagnostic_snapshot(self):
        result = self.stats
        now = self._clock()
        result.update(
            camera="本地录像实时输入",
            decoder_backend=self.decoder_backend,
            stop_requested=self._stop.is_set(),
            last_frame_age_seconds=max(0.0, now - received_time(self.latest, now)),
        )
        return result

    def __enter__(self):
        if self._started or self._stop.is_set():
            raise RuntimeError("实时素材源已启动或关闭，不能重复使用。")
        self._started = True
        self._thread.start()
        return self

    def __exit__(self, *args):
        self._stop.set()
        if self._started and self._thread.ident is not None:
            self._thread.join(timeout=self.STOP_SECONDS)

    def close(self):
        self.__exit__(None, None, None)

    def _play(self, path):
        origin = self._next_clip_at
        first_media = previous_media = None
        with self._open_video(str(path)) as source:
            if not source.streams.video:
                raise ValueError("实时输入素材缺少视频轨道。")
            stream = source.streams.video[0]
            stream.codec_context.thread_count = 2
            rate = float(stream.average_rate or 25)
            if not isfinite(rate) or rate <= 0:
                raise ValueError("实时输入素材的帧率无效。")
            interval = 1 / rate
            self.fps = rate
            with self._lock:
                self._state["source_fps"] = rate
            for frame in source.decode(video=0):
                if self._stop.is_set():
                    return
                time_base = frame.time_base or stream.time_base
                if frame.pts is None or time_base is None or time_base <= 0 or frame.is_corrupt:
                    raise ValueError("实时输入素材的画面时间戳无效或画面损坏。")
                media = frame.pts * time_base
                if previous_media is not None and media <= previous_media:
                    raise ValueError("实时输入素材的时间戳未连续递增。")
                if first_media is None:
                    first_media = media
                previous_media = media
                captured_at = origin + float(media - first_media)
                self._next_clip_at = captured_at + interval
                with self._lock:
                    self._state["source_frames"] += 1
                    self._state["sequence"] += 1
                    self._state.update(last_source_pts=frame.pts, time_base=str(time_base))
                    sequence = self._state["sequence"]
                remaining = captured_at - self._clock()
                if remaining > 0 and self._wait(remaining):
                    return
                # 先跳过过期帧，再做颜色转换，避免越处理越落后。
                if self._clock() - captured_at > interval:
                    with self._lock:
                        self._state["source_skipped"] += 1
                    continue
                image = frame.to_ndarray(format="bgr24")
                received_at = self._clock()
                with self._lock:
                    self.latest = CameraFrame(
                        captured_at,
                        image,
                        received_at=received_at,
                        stream_id=self._state["stream_id"],
                        sequence=sequence,
                        source_pts=frame.pts,
                        time_base=time_base,
                    )
                    self._state["source_emitted"] += 1
                self._receive_rate.record(received_at)

    def _run(self):
        with self._lock:
            self._state["running"] = True
        self._next_clip_at = self._clock()
        logger = logging.getLogger("sport_vision.client")
        try:
            while not self._stop.is_set():
                emitted_before = self.stats["source_emitted"]
                errors = []
                for index, path in enumerate(self.playlist, 1):
                    if self._stop.is_set():
                        break
                    with self._lock:
                        self._state.update(video=redact(path), video_index=index)
                    try:
                        self._play(path)
                    except Exception as error:
                        if self._stop.is_set():
                            break
                        errors.append(redact(error))
                        with self._lock:
                            self._state["last_source_error"] = redact(error)
                        logger.warning(
                            "跳过不可用的实时输入素材：%s\n%s",
                            redact(path),
                            exception_details(error),
                        )
                if self._stop.is_set():
                    break
                if self.stats["source_emitted"] == emitted_before:
                    reason = errors[-1] if errors else "解码持续落后于素材播放时钟"
                    raise RuntimeError("实时素材输入没有可用画面：" + reason)
                with self._lock:
                    self._state["loops"] += 1
        except Exception as error:
            if not self._stop.is_set():
                with self._lock:
                    self.error = redact(error)
                logger.error("实时素材源已中断\n%s", exception_details(error))
        finally:
            with self._lock:
                self._state["running"] = False
