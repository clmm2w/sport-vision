"""录像按原速推理并运行正式同步测试；可叠加两台真实摄像头取流和录像。"""

from collections import defaultdict
import json
import multiprocessing
from pathlib import Path
from threading import Event, Lock
from time import monotonic

import numpy as np

from sport_vision.application.controller import ControllerServices, StationController
from sport_vision.application.quad_controller import QuadController
from sport_vision.application.recording_test_formal import _CameraRoundRecording
from sport_vision.camera.camera_credentials import load_prefill_password
from sport_vision.camera.camera_feed import CameraFeed
from sport_vision.camera.camera_frames import received_time
from sport_vision.camera.camera_source import hikvision_url
from sport_vision.camera.network_feed import read_network
from sport_vision.common.diagnostics import redact
from sport_vision.common.paths import CLIENT_DIR
from sport_vision.common.ui_text import ChineseArgumentParser
from sport_vision.media.playback import VideoPlayback
from sport_vision.media.stream_recording import camera_recording
from sport_vision.storage.client_records import ClientRecords
from sport_vision.storage.client_settings import ClientSettings
from sport_vision.vision.pose_worker import QueuedPoseWorker


class SilentBell:
    error = ""
    busy = False

    def play(self):
        pass

    def close(self):
        pass


def load_live_sources(
    hosts, *, settings_path=CLIENT_DIR / "settings.json", password_loader=load_prefill_password
):
    """只接受已保存设备；返回值含密码，仅供进程内部连接使用。"""
    if len(hosts) != 2 or len(set(hosts)) != 2:
        raise ValueError("请选择两个不同的已配置摄像头。")
    devices = ClientSettings(settings_path).load().get("quad_devices", [])
    sources = []
    for host in hosts:
        matches = [row for row in devices if row.get("host") == host]
        if len(matches) != 1:
            raise ValueError(f"客户端配置中无法唯一匹配摄像头：{host}")
        row = matches[0]
        port, username = row.get("port", 554), row.get("username", "admin")
        password = password_loader(host, port, username)
        if not password:
            raise ValueError(f"没有找到摄像头 {host} 的已保存密码，请先在客户端配置。")
        sources.append(
            hikvision_url(
                host=host,
                username=username,
                password=password,
                port=port,
                channel=row.get("channel", 1),
                substream=row.get("substream", False),
            )
        )
    return sources


def camera_sample(host, feed, *, now=None):
    """报告仅写已知非敏感字段，不序列化连接地址或完整对象。"""
    now = monotonic() if now is None else now
    snapshot = feed.diagnostic_snapshot()
    latest = feed.latest
    frame_age = max(0, now - received_time(latest, now)) if latest is not None else None
    packet_received_at = snapshot.get("last_packet_received_at")
    packet_age = (
        max(0, now - packet_received_at)
        if packet_received_at is not None
        else snapshot.get("last_packet_age_seconds")
    )
    ready = latest is not None and not feed.error and frame_age <= 2
    if feed.error:
        condition = "explicit_error"
    elif ready:
        condition = "healthy"
    elif packet_age is not None and packet_age <= 2:
        condition = "packets_without_frames"
    else:
        condition = "no_packets"
    keys = (
        "connection_attempt",
        "stream_id",
        "decoder_backend",
        "last_packet_sequence",
        "last_packet_pts",
        "last_packet_dts",
        "last_packet_time_base",
        "decode_queue_size",
        "decode_queue_capacity",
        "last_frame_sequence",
        "last_frame_source_pts",
        "last_frame_age_seconds",
        "last_packet_age_seconds",
        "stop_requested",
    )
    return dict(
        host=host,
        receive_fps=feed.receive_fps,
        ready=ready,
        condition=condition,
        frame_age_seconds=frame_age,
        packet_age_seconds=packet_age,
        error="摄像头取流异常" if feed.error else "",
        diagnostic={key: snapshot[key] for key in keys if key in snapshot},
    )


class ReplayFeed(CameraFeed):
    """只读本地文件，保留正式解码、共享原包录像及实时节拍。"""

    def __init__(self, index, *, local_video, **kwargs):
        super().__init__(index, **kwargs)
        self.local_video = Path(local_video)

    def __enter__(self):
        # 本地模拟无需占用真实摄像头锁；_read 永远不使用哨兵 RTSP 地址。
        self._thread.start()
        return self

    def _read(self):
        self._connection_attempt += 1
        try:
            read_network(self, source=self.local_video, realtime=True)
            if not self._stop.is_set():
                raise RuntimeError("模拟录像已播放完，请提供足够长的素材。")
        except Exception as error:
            if not self._stop.is_set():
                self.error = redact(error)
                self._stream_failed(self.error)


class Profile:
    def __init__(self):
        self.lock = Lock()
        self.phase = "idle"
        self.running_epoch = 0
        self.results = defaultdict(list)
        self.workers = defaultdict(list)

    def observe(self, lane, result):
        captured_at = result.metadata[0] if result.metadata is not None else None
        with self.lock:
            self.results[lane].append(
                dict(
                    phase=self.phase,
                    running_epoch=self.running_epoch,
                    finished_at=result.finished_at,
                    inference_ms=1000 * (result.finished_at - result.started_at),
                    queue_ms=1000 * (result.started_at - result.submitted_at),
                    capture_to_result_ms=(
                        1000 * (result.finished_at - captured_at)
                        if captured_at is not None
                        else None
                    ),
                    detected=bool(result.poses),
                    error=redact(result.error) if result.error is not None else "",
                )
            )

    def summary(self, lane):
        with self.lock:
            results = list(self.results[lane])
            workers = list(self.workers[lane])
        answer = {}
        for name, rows in (
            ("all_results", results),
            ("running_results", [row for row in results if row["phase"] == "running"]),
        ):
            summary = dict(
                results=len(rows),
                detected_results=sum(row["detected"] for row in rows),
                result_errors=[row["error"] for row in rows if row["error"]],
                max_result_gap_seconds=max(
                    (
                        b["finished_at"] - a["finished_at"]
                        for a, b in zip(rows, rows[1:])
                        if name != "running_results" or a["running_epoch"] == b["running_epoch"]
                    ),
                    default=0,
                ),
            )
            for key in ("inference_ms", "queue_ms", "capture_to_result_ms"):
                values = [row[key] for row in rows if row[key] is not None]
                summary[key] = (
                    dict(
                        median=float(np.median(values)),
                        p95=float(np.percentile(values, 95)),
                        maximum=float(max(values)),
                    )
                    if values
                    else None
                )
            answer[name] = summary
        answer["queue_counts"] = {
            key: sum(worker.stats.get(key, 0) for worker in workers)
            for key in ("submitted", "completed", "skipped", "stale", "errors")
        }
        answer["backends"] = [worker.stats.get("backend", {}) for worker in workers]
        return answer


class ProfiledWorker(QueuedPoseWorker):
    def __init__(self, *args, profile, lane, **kwargs):
        super().__init__(*args, **kwargs)
        self.profile, self.lane = profile, lane
        with profile.lock:
            profile.workers[lane].append(self)

    def take_result(self):
        result = super().take_result()
        if result is not None:
            self.profile.observe(self.lane, result)
        return result


def check_record(row):
    problems = []
    if row.get("count") is None or not row.get("started_at"):
        problems.append("缺少正式开测成绩")
    if row.get("end_reason") != "completed" or abs(row.get("elapsed", 0) - 60) > 0.1:
        problems.append("未完整运行六十秒")
    if row.get("video_error") or not row.get("video_path"):
        problems.append("录像保存失败")
    playback = None
    if row.get("video_path"):
        try:
            with VideoPlayback(Path(row["video_path"])) as video:
                playback = dict(video.metadata)
                video.seek(0)
                video.seek(max(0, playback["duration"] - 0.2))
                if playback["duration"] < 59:
                    problems.append("录像时长短于完整正式测试")
        except Exception as error:
            problems.append("录像回看失败：" + redact(error))
    return dict(record=row, passed=not problems, problems=problems, playback=playback)


def main(argv=None):
    multiprocessing.freeze_support()
    parser = ChineseArgumentParser(description=__doc__)
    parser.add_argument("--video-a", type=Path, required=True, help="一路本地录像，需足够长")
    parser.add_argument("--video-b", type=Path, help="二路本地录像，双路测试时必填")
    parser.add_argument("--rounds", type=int, default=3, help="完整六十秒轮次数，默认三轮")
    parser.add_argument("--lanes", type=int, choices=(1, 2), default=2, help="模拟一路或两路")
    parser.add_argument("--report", type=Path, required=True, help="新的 JSON 报告路径")
    parser.add_argument(
        "--live-hosts",
        nargs=2,
        metavar=("一路IP", "二路IP"),
        help="叠加两台已在客户端配置的摄像头取流与录像；推理仍使用录像素材",
    )
    args = parser.parse_args(argv)
    if args.rounds < 1:
        parser.error("轮次数必须至少为一。")
    if args.lanes == 2 and args.video_b is None:
        parser.error("双路测试需要提供 --video-b。")
    if args.live_hosts and args.lanes != 2:
        parser.error("真实双摄像头组合测试需要 --lanes 2。")
    try:
        live_sources = load_live_sources(args.live_hosts) if args.live_hosts else []
    except (ValueError, OSError) as error:
        parser.error(redact(error))
    videos = [args.video_a] + ([args.video_b] if args.lanes == 2 else [])
    videos = [path.expanduser().resolve() for path in videos]
    for path in videos:
        if not path.is_file():
            parser.error(f"本地录像不存在：{path}")
        try:
            with VideoPlayback(path) as video:
                video.seek(0)
                if video.metadata["duration"] < args.rounds * 65 + 30:
                    parser.error(f"素材过短，请至少准备 {args.rounds * 65 + 30} 秒：{path}")
        except ValueError as error:
            parser.error(f"模拟素材无法读取：{error}")
    report_path = args.report.expanduser().resolve()
    data_dir = report_path.with_name(report_path.stem + "-data")
    if report_path.exists() or data_dir.exists():
        parser.error("报告或配套数据目录已存在，请指定新的报告路径。")
    data_dir.mkdir(parents=True)
    profile = Profile()
    lanes = (0,) if args.lanes == 1 else (0, 2)
    sources = {
        f"rtsp://replay-lane-{lane + 1}.invalid/stream": path for lane, path in zip(lanes, videos)
    }
    state, errors, samples, rounds = {}, [], [], []
    feeds, stations, recorders = {}, [], []
    real_feeds = {}
    live_ready = False
    state_lock = Lock()
    closed = Event()
    started = monotonic()
    last_sample = last_progress = started - 10
    created_stations = 0
    failure = ""
    failure_snapshot = None

    def receive(kind, value):
        nonlocal state
        if kind == "state":
            with state_lock:
                state = value
            with profile.lock:
                if value.get("phase") == "running" and profile.phase != "running":
                    profile.running_epoch += 1
                profile.phase = value.get("phase", "idle")
        elif kind == "error":
            with state_lock:
                errors.append(redact(value))
        elif kind == "closed":
            closed.set()

    def make_station(callback, **kwargs):
        nonlocal created_stations
        lane = created_stations
        created_stations += 1

        def make_feed(index, **feed_options):
            if index not in sources:
                raise ValueError("模拟器拒绝访问未配置的输入源。")
            feed = ReplayFeed(index, local_video=sources[index], **feed_options)
            feeds[lane] = feed
            return feed

        def make_recorder(*args, **options):
            if live_sources:
                camera = real_feeds[lane]
                if camera.latest is None or camera.error:
                    raise OSError("真实摄像头当前没有可录制的画面。")
                recorder = camera_recording(
                    args[0], source=live_sources[lanes.index(lane)], camera=camera
                )
                recorder = _CameraRoundRecording(recorder, lambda: real_feeds.get(lane))
            else:
                recorder = camera_recording(*args, **options)
            recorders.append((lane, recorder))
            return recorder

        station = StationController(
            callback,
            services=ControllerServices(
                feed=make_feed,
                situp_worker=lambda *a, **kw: ProfiledWorker(*a, profile=profile, lane=lane, **kw),
                recorder=make_recorder,
            ),
            **kwargs,
        )
        stations.append(station)
        return station

    def poll():
        nonlocal last_sample, last_progress, failure_snapshot
        now = monotonic()
        with state_lock:
            latest = dict(state)
            current_errors = list(errors)
        real_samples = [
            dict(station_id=lane + 1, **camera_sample(host, real_feeds[lane], now=now))
            for lane, host in zip(lanes, args.live_hosts or [])
            if lane in real_feeds
        ]
        if now - last_sample >= 1:
            last_sample = now
            sample = dict(
                elapsed_seconds=round(now - started, 3),
                phase=latest.get("phase"),
                remaining=latest.get("remaining"),
                lanes=[
                    dict(
                        station_id=lane + 1,
                        detection_fps=row.get("detection_fps", 0),
                        receive_fps=row.get("receive_fps", 0),
                        observed_age_seconds=(
                            max(0, now - row["observed_at"])
                            if row.get("observed_at") is not None
                            else None
                        ),
                        count=row.get("count"),
                        decoder_backend=row.get("decode_backend"),
                        inference_backend=row.get("inference_backend", {}),
                        recording_status=row.get("recording_status"),
                        source=feeds[lane].diagnostic_snapshot() if lane in feeds else {},
                        queue_counts={
                            key: sum(worker.stats.get(key, 0) for worker in profile.workers[lane])
                            for key in ("submitted", "completed", "skipped", "stale", "errors")
                        },
                    )
                    for lane in lanes
                    for row in [latest.get("lanes", [{}] * 4)[lane]]
                ],
                real_cameras=real_samples,
            )
            samples.append(sample)
            with (data_dir / "samples.jsonl").open("a", encoding="utf-8") as output:
                output.write(json.dumps(sample, ensure_ascii=False) + "\n")
        if now - last_progress >= 10:
            last_progress = now
            details = " / ".join(
                f"{lane + 1}号 {latest.get('lanes', [{}] * 4)[lane].get('detection_fps', 0):.1f}帧/秒"
                for lane in lanes
            )
            print(
                f"已运行 {now - started:.0f} 秒，{latest.get('feedback', '正在初始化')}；{details}",
                flush=True,
            )
        if current_errors:
            raise RuntimeError("；".join(current_errors))
        for feed in list(feeds.values()):
            if feed.error:
                raise RuntimeError("模拟输入中断：" + feed.error)
        if live_ready:
            for camera in real_samples:
                if not camera["ready"]:
                    failure_snapshot = dict(
                        elapsed_seconds=now - started,
                        phase=latest.get("phase"),
                        remaining=latest.get("remaining"),
                        **camera,
                        real_cameras=real_samples,
                    )
                    messages = {
                        "explicit_error": "报告了取流或解码错误，请检查设备与诊断日志。",
                        "no_packets": "超过两秒没有收到新视频包，请检查设备与网络。",
                        "packets_without_frames": "仍在收包，但超过两秒没有新的解码画面。",
                    }
                    raise RuntimeError(
                        f"{camera['station_id']}号真实摄像头（{camera['host']}）"
                        + messages[camera["condition"]]
                    )
        return latest

    def wait(predicate, timeout=90):
        deadline = monotonic() + timeout
        while monotonic() < deadline:
            latest = poll()
            if predicate(latest):
                return latest
            if closed.is_set():
                raise RuntimeError("模拟控制器提前退出。")
            Event().wait(0.02)
        raise RuntimeError("模拟检查超时：" + str(state.get("feedback", "尚未就绪")))

    controller = None
    try:
        for lane, source in zip(lanes, live_sources):
            camera = CameraFeed(source, retry=True, hardware_decode=True, decode_max_side=960)
            camera.__enter__()
            real_feeds[lane] = camera
        if live_sources:
            wait(
                lambda _row: all(
                    camera_sample(host, real_feeds[lane])["ready"]
                    for lane, host in zip(lanes, args.live_hosts)
                ),
                timeout=30,
            )
            live_ready = True
            print("两台真实摄像头已就绪，正在加载录像推理。", flush=True)
        controller = QuadController(
            receive,
            data_dir,
            station_factory=make_station,
            enabled_lanes=lanes,
            bell_factory=SilentBell,
        )
        controller.command(
            "connect",
            lanes=[
                dict(
                    station_id=str(lane + 1),
                    source=f"rtsp://replay-lane-{lane + 1}.invalid/stream",
                    device_key=f"replay-{lane + 1}",
                    device_name=f"{lane + 1}号录像模拟机位",
                )
                for lane in lanes
            ],
        )
        wait(lambda row: row.get("can_prepare"))
        for number in range(1, args.rounds + 1):
            controller.command(
                "prepare",
                students=[dict(student_id=f"模拟{number}-{lane + 1}") for lane in lanes],
                speech_enabled=False,
                recording_enabled=True,
            )
            running = wait(lambda row: row.get("phase") == "running")
            final = wait(lambda row: row.get("can_next"))
            checks = [check_record(row) for row in final["records"]]
            shared_starts = {item["record"].get("started_at") for item in checks}
            passed = (
                len(checks) == args.lanes
                and all(item["passed"] for item in checks)
                and len(shared_starts) == 1
                and None not in shared_starts
                and len({item["record"].get("video_path") for item in checks}) == args.lanes
            )
            rounds.append(
                dict(round=number, start_at=running["start_at"], passed=passed, checks=checks)
            )
            if not passed:
                raise RuntimeError("正式轮次、同步时间、成绩保存或录像回看校验失败。")
            print(f"第 {number} 轮已完成，成绩保存与录像回看检查通过。", flush=True)
            controller.command("next")
            wait(lambda row: not row.get("has_group") and row.get("can_prepare"))
        persisted = ClientRecords(data_dir / "records.sqlite3").list_attempts()
        if len(persisted) != args.rounds * args.lanes:
            raise RuntimeError("独立记录库中的正式记录数量不正确。")
    except (Exception, KeyboardInterrupt) as error:
        failure = "用户中断模拟测试。" if isinstance(error, KeyboardInterrupt) else redact(error)
        if failure_snapshot is None:
            failure_snapshot = dict(
                elapsed_seconds=monotonic() - started,
                phase=state.get("phase"),
                remaining=state.get("remaining"),
                condition="test_exception",
                real_cameras=[
                    dict(station_id=lane + 1, **camera_sample(host, real_feeds[lane]))
                    for lane, host in zip(lanes, args.live_hosts or [])
                    if lane in real_feeds
                ],
            )
    finally:
        if controller is not None:
            controller.close()
            deadline = monotonic() + 45
            while not closed.is_set() and monotonic() < deadline:
                Event().wait(0.1)
            controller._thread.join(timeout=2)
        real_camera_snapshots = [
            dict(station_id=lane + 1, **camera_sample(host, real_feeds[lane]))
            for lane, host in zip(lanes, args.live_hosts or [])
            if lane in real_feeds
        ]
        for camera in real_feeds.values():
            camera.__exit__(None, None, None)
            camera._thread.join(timeout=5)
        for child in multiprocessing.active_children():
            child.join(timeout=2)
        resources = dict(
            controller_closed=controller is None or closed.is_set(),
            controller_thread_alive=controller is not None and controller._thread.is_alive(),
            real_camera_threads_alive=[
                lane + 1 for lane, feed in real_feeds.items() if feed._thread.is_alive()
            ],
            station_threads_alive=[
                i + 1 for i, station in enumerate(stations) if station._thread.is_alive()
            ],
            feed_threads_alive=[
                lane + 1 for lane, feed in feeds.items() if feed._thread.is_alive()
            ],
            inference_threads_alive=[
                lane + 1
                for lane, workers in profile.workers.items()
                for worker in workers
                if worker._thread.is_alive()
            ],
            recording_threads_alive=[
                lane + 1
                for lane, recorder in recorders
                if getattr(recorder, "_thread", None) is not None and recorder._thread.is_alive()
            ],
            child_processes_alive=[child.pid for child in multiprocessing.active_children()],
        )
        clean = (
            resources["controller_closed"]
            and not resources["controller_thread_alive"]
            and not any(
                resources[key]
                for key in (
                    "station_threads_alive",
                    "feed_threads_alive",
                    "real_camera_threads_alive",
                    "inference_threads_alive",
                    "recording_threads_alive",
                    "child_processes_alive",
                )
            )
        )
        if not clean and not failure:
            failure = "退出后仍有后台资源未释放。"
        report = dict(
            passed=not failure and not errors and len(rounds) == args.rounds,
            passed_scope="完整轮次、同步开测、成绩保存、录像回看及资源退出；不含性能阈值。",
            error=failure,
            failure_snapshot=failure_snapshot,
            errors=errors,
            elapsed_seconds=monotonic() - started,
            videos=[str(path) for path in videos],
            lanes=args.lanes,
            virtual_station_ids=[lane + 1 for lane in lanes],
            requested_rounds=args.rounds,
            data_dir=str(data_dir),
            input_mode="live_capture_recording_with_replay_inference"
            if live_sources
            else "local_realtime_shared_packets",
            real_cameras=real_camera_snapshots,
            limitations=[
                "真实摄像头负责取流和录像，动作推理由录像素材驱动。"
                if live_sources
                else "不包含真实摄像头和网络传输。",
                "不包含 Qt 窗口刷新；组合测试比实际双摄像头多两路素材解码。"
                if live_sources
                else "不包含 Qt 窗口刷新。",
                "计数未经逐次人工标注核验。",
                "取流解码保留最新帧；队列 skipped 统计推理待处理帧替换，不代表网络丢包。",
            ],
            rounds=rounds,
            metrics={str(lane + 1): profile.summary(lane) for lane in lanes},
            resources=resources,
            samples=samples,
        )
        with report_path.open("x", encoding="utf-8") as output:
            json.dump(report, output, ensure_ascii=False, indent=2)
    print("模拟检查完成，报告：" + str(report_path), flush=True)
    if failure:
        print("模拟检查未通过：" + failure, flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
