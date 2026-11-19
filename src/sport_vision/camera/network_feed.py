"""One demux connection, independent bounded decode and recording queues."""

from collections import deque
from contextlib import contextmanager
from queue import Empty, Full, Queue
from threading import Event, Thread
from time import monotonic
from uuid import uuid4
import logging

import av

from sport_vision.camera.camera_frames import CameraFrame
from sport_vision.common.diagnostics import exception_details, redact
from sport_vision.common.ffmpeg_logging import initialize_ffmpeg_logging
from sport_vision.media.stream_packets import EncodedPacket, StreamInfo


NETWORK_CLOCK_SYNC_SECONDS = 0.5


@contextmanager
def _capture_diagnostics(history):
    """每次原生调用后释放捕获列表，只留最近的警告和错误供断流排查。"""
    initialize_ffmpeg_logging()
    records = []
    try:
        with av.logging.Capture(local=True) as records:
            yield
    finally:
        for level, component, message in records:
            if level <= av.logging.WARNING:
                history.append(redact(f"{component}: {message}").strip()[:2048])


def _demux(incoming, stream, history):
    packets = iter(incoming.demux(stream))
    while True:
        with _capture_diagnostics(history):
            try:
                packet = next(packets)
            except StopIteration:
                return
        yield packet


def _decoder(feed, stream):
    """硬解失败仅在建流阶段回退；原始录像依旧只接收压缩包。"""
    logger = logging.getLogger("sport_vision.client")
    if feed.hardware_decode and not feed._hardware_decode_failed:
        try:
            from av.codec.hwaccel import HWAccel

            context = av.CodecContext.create(
                stream.codec_context.name,
                "r",
                hwaccel=HWAccel("cuda", device="0", allow_software_fallback=True),
            )
            context.extradata = stream.codec_context.extradata
            context.thread_count = 1
            feed.decoder_backend = "cuda_decode" if context.is_hwaccel else "software_decode"
            return context
        except Exception as error:
            logger.warning(
                "显卡解码初始化不可用，改用 CPU；相机状态=%s\n%s",
                feed.diagnostic_snapshot(),
                exception_details(error),
            )
            feed._hardware_decode_failed = True
    context = av.CodecContext.create(stream.codec_context.name, "r")
    context.extradata = stream.codec_context.extradata
    context.thread_count = 2
    feed.decoder_backend = "software_decode"
    return context


def read_network(feed, source=None, *, realtime=False):
    """Runs on CameraFeed's capture thread; file input is only for regression replay."""
    source = feed._index if source is None else source
    network = isinstance(source, str) and source.lower().startswith(("rtsp://", "rtsps://"))
    options = {"rtsp_transport": "tcp"} if network else {}
    packets = Queue(maxsize=64)
    producer_done = Event()
    decode_failed = Event()
    token = uuid4().hex
    sequence = 0
    decoder = None
    failures = []
    logger = logging.getLogger("sport_vision.client")
    recent_demux = deque(maxlen=12)
    incoming = None
    stage = "建立连接"
    feed._network_diagnostics = {
        "stream_id": token,
        "transport": "tcp" if network else "本地文件",
        "connect_timeout_seconds": 3,
        "read_timeout_seconds": 1,
        "decode_queue_capacity": packets.maxsize,
    }
    try:
        with _capture_diagnostics(recent_demux):
            incoming = av.open(str(source), options=options, timeout=(3, 1))
        if not incoming.streams.video:
            raise RuntimeError("摄像头没有可用的视频轨道。")
        stream = incoming.streams.video[0]
        info = StreamInfo(
            token=token,
            template=stream,
            codec=stream.codec_context.name,
            width=stream.width,
            height=stream.height,
            time_base=stream.time_base,
            rate=stream.average_rate,
        )
        feed.stream_info = info
        if stream.average_rate and 1 <= float(stream.average_rate) <= 120:
            feed.fps = float(stream.average_rate)
        # The decoder owns its context; demux and mux never share mutable packets.
        stage = "初始化解码器"
        context = _decoder(feed, stream)
        packet_time_base = stream.time_base
        logger.info(
            "摄像头视频流已连接；相机状态=%s；编码=%s；分辨率=%sx%s；帧率=%s；时间基准=%s",
            feed.diagnostic_snapshot(),
            info.codec,
            info.width,
            info.height,
            info.rate,
            info.time_base,
        )

        def decode():
            anchor = last_pts = None
            sync_started_at = None
            clock_ready = not network
            frame_sequence = 0
            recent_decode = deque(maxlen=12)
            last_packet = None

            def publish(frames, received_at):
                nonlocal anchor, last_pts, sync_started_at, clock_ready, frame_sequence
                for frame in frames:
                    # FFmpeg's drain frames can omit time_base; their PTS still
                    # uses the validated packet clock of this decoder context.
                    time_base = frame.time_base or packet_time_base
                    if frame.pts is None or time_base is None or frame.is_corrupt:
                        raise RuntimeError("视频帧缺少有效时间戳或已损坏，请重新连接摄像头。")
                    if time_base != packet_time_base:
                        raise RuntimeError("摄像头视频时间基准发生变化，请重新测试。")
                    media_time = frame.pts * time_base
                    if last_pts is not None and media_time <= last_pts:
                        raise RuntimeError("摄像头视频时间戳回退，请重新测试。")
                    last_pts = media_time
                    if anchor is None:
                        anchor = received_at - float(media_time)
                        sync_started_at = received_at
                    if not clock_ready:
                        # RTSP probing can buffer several hundred milliseconds
                        # before demux returns its first packet. Observe fresh
                        # arrivals before fixing the mapping; a first-frame
                        # anchor would otherwise leave every later frame in
                        # the future and prevent the athlete from starting.
                        anchor = min(anchor, received_at - float(media_time))
                        if received_at - sync_started_at < NETWORK_CLOCK_SYNC_SECONDS:
                            continue
                        clock_ready = True
                    captured_at = anchor + float(media_time)
                    if (network or realtime) and captured_at > received_at + 0.75:
                        raise RuntimeError("摄像头视频时间戳异常跳变，请重新测试。")
                    # Keep one fixed PTS mapping after startup. Small arrival
                    # jitter may deliver a frame ahead of that clock; publish
                    # when it is due instead of changing scoring intervals or
                    # allowing an early test deadline. This decoder wait is
                    # bounded by the jump guard and can be cancelled.
                    if network or realtime:
                        while True:
                            remaining = captured_at - monotonic()
                            if remaining <= 0:
                                break
                            if feed._stop.wait(remaining):
                                return
                    frame_sequence += 1
                    limit = feed.decode_max_side
                    if limit is not None and max(frame.width, frame.height) > limit:
                        ratio = limit / max(frame.width, frame.height)
                        # 在 YUV→BGR 时一次缩放，避免先生成完整 2K BGR，再在
                        # 预览、推理和跨进程传输中重复复制和缩放它。
                        image = frame.reformat(
                            width=max(1, round(frame.width * ratio)),
                            height=max(1, round(frame.height * ratio)),
                            format="bgr24",
                            interpolation="FAST_BILINEAR",
                            threads=1,
                        ).to_ndarray()
                    else:
                        image = frame.to_ndarray(format="bgr24")
                    feed.latest = CameraFrame(
                        captured_at,
                        image,
                        received_at=received_at,
                        stream_id=token,
                        sequence=frame_sequence,
                        source_pts=frame.pts,
                        time_base=time_base,
                    )
                    feed.note_received_frame()
                    feed.error = ""
                    feed._network_diagnostics.update(
                        last_frame_sequence=frame_sequence,
                        last_frame_source_pts=frame.pts,
                        last_frame_captured_at=captured_at,
                        last_frame_received_at=received_at,
                    )

            try:
                while not feed._stop.is_set():
                    try:
                        packet = packets.get(timeout=0.05)
                    except Empty:
                        if producer_done.is_set():
                            break
                        continue
                    encoded = av.Packet(packet.data)
                    last_packet = {
                        "sequence": packet.sequence,
                        "pts": packet.pts,
                        "dts": packet.dts,
                        "time_base": str(packet.time_base),
                        "received_at": packet.received_at,
                    }
                    encoded.pts, encoded.dts = packet.pts, packet.dts
                    encoded.time_base, encoded.duration = packet.time_base, packet.duration
                    with _capture_diagnostics(recent_decode):
                        frames = context.decode(encoded)
                    publish(frames, packet.received_at)
                if not feed._stop.is_set():
                    with _capture_diagnostics(recent_decode):
                        frames = context.decode(None)
                    publish(frames, monotonic())
            except Exception as error:
                log = logger.info if feed._stop.is_set() else logger.error
                log(
                    "摄像头解码结束（%s）；相机状态=%s；当前解码包=%s；队列=%s/%s；"
                    "最近 FFmpeg 警告或错误=%s\n%s",
                    "主动关闭" if feed._stop.is_set() else "异常中断",
                    feed.diagnostic_snapshot(),
                    last_packet,
                    packets.qsize(),
                    packets.maxsize,
                    list(recent_decode),
                    exception_details(error),
                )
                if isinstance(error, av.error.FFmpegError) and context.is_hwaccel:
                    feed._hardware_decode_failed = True
                    logging.getLogger("sport_vision.client").warning(
                        "显卡解码出错，本流中断；下次连接改用 CPU：%s", type(error).__name__
                    )
                failures.append(
                    str(error)
                    if isinstance(error, RuntimeError)
                    else "摄像头视频解码失败，请重新测试。"
                )
                decode_failed.set()

        decoder = Thread(target=decode, daemon=True)
        decoder.start()
        previous_dts = first_dts = None
        started = monotonic()
        have_keyframe = False
        stage = "接收视频包"
        for packet in _demux(incoming, stream, recent_demux):
            if feed._stop.is_set():
                break
            if decode_failed.is_set():
                raise RuntimeError(failures[0])
            if not packet.size:
                continue
            feed._network_diagnostics["current_packet"] = {
                "pts": packet.pts,
                "dts": packet.dts,
                "time_base": str(packet.time_base),
                "size": packet.size,
                "is_keyframe": packet.is_keyframe,
            }
            if packet.dts is None or packet.pts is None:
                # RTSP can start with an untimed keyframe before its RTP clock
                # is established. Wait for a timed keyframe; never invent times
                # or tolerate missing timestamps once decoding has started.
                if network and not have_keyframe:
                    continue
                raise RuntimeError("摄像头码流缺少有效时间戳，请重新测试。")
            if packet.time_base is None or packet.time_base <= 0:
                raise RuntimeError("摄像头码流缺少有效时间基准，请重新测试。")
            if packet_time_base is None:
                packet_time_base = packet.time_base
            if packet.time_base != packet_time_base:
                raise RuntimeError("摄像头码流时间基准发生变化，请重新测试。")
            if previous_dts is not None and packet.dts <= previous_dts:
                raise RuntimeError("摄像头码流时间戳发生回退，请重新测试。")
            previous_dts = packet.dts
            if first_dts is None:
                first_dts = packet.dts
            if realtime and feed._stop.wait(
                max(0, started + float((packet.dts - first_dts) * packet.time_base) - monotonic())
            ):
                break
            sequence += 1
            snapshot = EncodedPacket(
                data=bytes(packet),
                pts=packet.pts,
                dts=packet.dts,
                time_base=packet.time_base,
                duration=packet.duration,
                is_keyframe=packet.is_keyframe,
                received_at=monotonic(),
                sequence=sequence,
            )
            feed._network_diagnostics.update(
                last_packet_sequence=sequence,
                last_packet_pts=packet.pts,
                last_packet_dts=packet.dts,
                last_packet_time_base=str(packet.time_base),
                last_packet_received_at=snapshot.received_at,
                decode_queue_size=packets.qsize(),
            )
            feed._publish_packet(info, snapshot)
            have_keyframe = have_keyframe or snapshot.is_keyframe
            if not have_keyframe:
                continue
            try:
                packets.put_nowait(snapshot)
            except Full:
                raise RuntimeError(
                    "视频解码队列已满，无法保证识别连续性，请检查设备负载后重测。"
                ) from None
        if network and not feed._stop.is_set():
            raise RuntimeError("摄像头视频流已断开，请重新测试。")
    except Exception as error:
        log = logger.info if feed._stop.is_set() else logger.error
        log(
            "摄像头取流结束（%s）；阶段=%s；相机状态=%s；队列=%s/%s；最近 FFmpeg 警告或错误=%s\n%s",
            "主动关闭" if feed._stop.is_set() else "异常中断",
            stage,
            feed.diagnostic_snapshot(),
            packets.qsize(),
            packets.maxsize,
            list(recent_demux),
            exception_details(error),
        )
        raise
    finally:
        producer_done.set()
        if decoder is not None:
            # The camera owner stays alive until native decoder cleanup finishes.
            decoder.join()
        if incoming is not None:
            try:
                incoming.close()
            except Exception as error:
                logger.error(
                    "摄像头取流资源关闭失败；相机状态=%s\n%s",
                    feed.diagnostic_snapshot(),
                    exception_details(error),
                )
                raise
        if feed._stop.is_set():
            logger.info("摄像头视频流已主动关闭；相机状态=%s", feed.diagnostic_snapshot())
    if failures:
        raise RuntimeError(failures[0])
