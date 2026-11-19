"""使用真实 Qt 页面比较同一录像的一路和两路完整测试；不连接现场摄像头。"""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import multiprocessing
from pathlib import Path
import sys
from threading import Lock
from time import monotonic
from unittest.mock import patch

import numpy as np
from PySide6.QtCore import QTimer, Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QApplication

from sport_vision.application.controller import ControllerServices, StationController
from sport_vision.application.quad_controller import QuadController
from sport_vision.common.ui_text import ChineseArgumentParser, status_name
from sport_vision.desktop.widgets import VideoPreview
from sport_vision.desktop.window import StationWindow
from sport_vision.media.playback import VideoPlayback


def load_support():
    """从明确的相邻脚本位置读取已有压力测试适配，不依赖工作目录。"""
    name = "sport_vision_desktop_benchmark_support"
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).with_name("benchmark_dual.py")
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def distribution(values):
    if not values:
        return dict(count=0, median=None, p95=None, maximum=None)
    return dict(
        count=len(values),
        median=float(np.median(values)),
        p95=float(np.percentile(values, 95)),
        maximum=float(max(values)),
    )


def frame_metrics(times):
    # 换轮的保存和倒数空档不能算作运行期画面卡顿。
    groups = defaultdict(list)
    for epoch, at in times:
        groups[epoch].append(at)
    gaps = [1000 * (b - a) for rows in groups.values() for a, b in zip(rows, rows[1:])]
    duration = sum(rows[-1] - rows[0] for rows in groups.values() if len(rows) > 1)
    intervals = sum(max(0, len(rows) - 1) for rows in groups.values())
    return dict(
        frames=len(times),
        fps=intervals / duration if duration else 0,
        interval_ms=distribution(gaps),
    )


def single_state(value):
    attempt = value.get("attempt")
    return dict(
        value,
        has_group=bool(attempt),
        can_prepare=bool(value.get("connected") and value.get("model_ready") and not attempt),
        records=[attempt] if attempt and value.get("can_next") else [],
        lanes=[dict(value), {}, {}, {}],
    )


class SinglePage:
    """将真正单人页接入统一驱动，保留其正式就位及计时规则。"""

    def __init__(self, window):
        self.window = window
        self.prepare, self.defer, self.next = (
            window.prepare_button,
            window.defer_button,
            window.next_button,
        )
        self.cards = [dict(preview=window.preview, student_id=window.student_id)]

    @property
    def state(self):
        return single_state(self.window.state)

    @property
    def controller(self):
        return self.window.controller


def main(argv=None):
    multiprocessing.freeze_support()
    parser = ChineseArgumentParser(description=__doc__)
    parser.add_argument("--video-a", type=Path, required=True, help="一路本地长录像")
    parser.add_argument("--video-b", type=Path, help="二路本地长录像，双路必填")
    parser.add_argument("--lanes", type=int, choices=(1, 2), default=2, help="启用一路或两路")
    parser.add_argument("--rounds", type=int, default=1, help="完整六十秒轮次数")
    parser.add_argument(
        "--prepare-at", type=float, default=20, help="首轮在素材第几秒点击准备，默认二十秒"
    )
    parser.add_argument("--report", type=Path, required=True, help="新的 JSON 报告路径")
    parser.add_argument(
        "--page",
        choices=("quad", "single"),
        default="quad",
        help="多人页公平调度对照或真正单人页体验基线",
    )
    args = parser.parse_args(argv)
    if args.page == "single" and args.lanes != 1:
        parser.error("真正单人页面基线必须使用 --lanes 1。")
    if (
        args.rounds < 1
        or not np.isfinite(args.prepare_at)
        or args.prepare_at < 0
        or (args.lanes == 2 and args.video_b is None)
    ):
        parser.error("轮次数至少为一，双路测试需要提供二路录像。")
    videos = [args.video_a] + ([args.video_b] if args.lanes == 2 else [])
    videos = [p.expanduser().resolve() for p in videos]
    for path in videos:
        if not path.is_file():
            parser.error(f"本地录像不存在：{path}")
        with VideoPlayback(path) as video:
            if video.metadata["duration"] < max(
                args.rounds * 65 + 45, args.prepare_at + (args.rounds - 1) * 75 + 70
            ):
                parser.error("素材过短，请准备足够覆盖模型加载、完整测试及换轮的本地录像。")
    report_path = args.report.expanduser().resolve()
    directory = report_path.with_name(report_path.stem + "-data")
    if report_path.exists() or directory.exists():
        parser.error("报告或配套目录已存在，请指定新路径。")
    directory.mkdir(parents=True)
    support = load_support()
    profile = support.Profile()
    enabled = (0,) if args.lanes == 1 else (0, 2)
    sources = {
        f"rtsp://desktop-replay-{lane + 1}.invalid/stream": path
        for lane, path in zip(enabled, videos)
    }
    feeds, stations, errors, rounds, samples, commands = {}, [], [], [], [], []
    paints, frames, paint_costs = defaultdict(list), defaultdict(list), defaultdict(list)
    heartbeat, source_offsets, run_starts = [], [], []
    heartbeat_by_phase = defaultdict(list)
    validation_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="界面对照录像验证")
    validation = None
    preview_lanes = {}
    preview_versions, painted_versions = defaultdict(int), {}
    lock = Lock()
    latest = {}
    started = monotonic()
    stage, stage_since, failure = "initializing", started, ""
    last_sample = last_progress = started - 10
    last_heartbeat = None
    closed_at = None
    created = 0
    controller = None
    application = QApplication.instance() or QApplication([sys.argv[0]])
    application.setFont(QFont("Microsoft YaHei UI", 10))

    def receive(callback, kind, value):
        nonlocal latest
        if kind == "state":
            state = single_state(value) if args.page == "single" else value
            with lock:
                latest = dict(state)
            with profile.lock:
                if value.get("phase") == "running" and profile.phase != "running":
                    profile.running_epoch += 1
                    actual_start = (
                        getattr(getattr(controller, "_session", None), "_started_at", None)
                        if args.page == "single"
                        else getattr(controller, "_start_at", None)
                    )
                    run_starts.append(
                        dict(
                            epoch=profile.running_epoch,
                            actual_start_monotonic=actual_start,
                            first_running_state_at=monotonic(),
                            source_at_first_running_state=[
                                dict(
                                    lane=lane + 1,
                                    source_pts=feed.latest.source_pts,
                                    time_base=str(feed.latest.time_base),
                                    captured_at=feed.latest[0],
                                    derived_start_media_seconds=(
                                        float(feed.latest.source_pts * feed.latest.time_base)
                                        + actual_start
                                        - feed.latest[0]
                                    )
                                    if actual_start is not None
                                    else None,
                                )
                                for lane, feed in feeds.items()
                                if feed.latest is not None
                            ],
                        )
                    )
                profile.phase = value.get("phase", "idle")
            for item in commands:
                accepted = (item["name"] == "prepare" and state.get("has_group")) or (
                    item["name"] == "next"
                    and not state.get("has_group")
                    and state.get("can_prepare")
                )
                if accepted and item.get("state_latency_ms") is None:
                    item["state_latency_ms"] = 1000 * (monotonic() - item["sent_at"])
        elif kind == "error":
            errors.append(str(value))
        callback(kind, value)

    def make_station(callback, **kwargs):
        nonlocal created
        lane = created
        created += 1

        def make_feed(index, **options):
            if index not in sources:
                raise ValueError("界面对照拒绝打开任何未映射的设备或网络地址。")
            if args.page == "quad":
                options.update(decode_max_side=960, hardware_decode=True)
            feed = support.ReplayFeed(index, local_video=sources[index], **options)
            feeds[lane] = feed
            return feed

        station = StationController(
            callback,
            services=ControllerServices(
                feed=make_feed,
                situp_worker=lambda *a, **kw: support.ProfiledWorker(
                    *a, profile=profile, lane=lane, **kw
                ),
            ),
            **kwargs,
        )
        stations.append(station)
        return station

    def make_quad(callback, data_dir, **kwargs):
        nonlocal controller
        controller = QuadController(
            lambda kind, value: receive(callback, kind, value),
            data_dir,
            station_factory=make_station,
            enabled_lanes=enabled,
            bell_factory=support.SilentBell,
        )
        return watch_commands(controller)

    def watch_commands(current):
        original = current.command

        def command(name, **values):
            if name in {"prepare", "next"}:
                commands.append(
                    dict(name=name, sent_at=monotonic(), state_latency_ms=None, gui_latency_ms=None)
                )
            original(name, **values)

        current.command = command
        return current

    def make_single(callback, **kwargs):
        nonlocal controller
        controller = make_station(lambda kind, value: receive(callback, kind, value), **kwargs)
        return watch_commands(controller)

    # 本地基准也不读取共享默认摄像头密码；所有输入源由映射工厂封闭。
    credential_patch = patch(
        "sport_vision.camera.camera_credentials.load_prefill_password", return_value=""
    )
    credential_patch.start()
    window = StationWindow(
        data_dir=directory, **({"controller_factory": make_single} if args.page == "single" else {})
    )
    window.setWindowTitle(f"桌面{'单路' if args.lanes == 1 else '双路'}对照 · 本地录像")
    window.speech_enabled.setChecked(False)
    panel = SinglePage(window) if args.page == "single" else window.dual
    if args.page == "quad":
        panel._factory = make_quad
        panel.lanes = enabled
    if args.page == "quad" and args.lanes == 1:
        panel.is_dual = False
        panel.mode_name = "单路对照"
        for picker in panel.lane_pickers:
            picker.hide()
        for lane, card in enumerate(panel.cards):
            panel.card_grid.removeWidget(card["widget"])
            card["widget"].setVisible(lane in enabled)
            if lane in enabled:
                panel.card_grid.addWidget(card["widget"], 0, 0)
    original_apply = window._apply_state if args.page == "single" else panel._apply

    def apply_state(value):
        original_apply(value)
        value = panel.state if args.page == "single" else value
        for item in commands:
            accepted = (item["name"] == "prepare" and value.get("has_group")) or (
                item["name"] == "next" and not value.get("has_group") and value.get("can_prepare")
            )
            if accepted and item.get("gui_latency_ms") is None:
                item["gui_latency_ms"] = 1000 * (monotonic() - item["sent_at"])

    if args.page == "single":
        window._apply_state = apply_state
    else:
        panel._apply = apply_state
    original_paint = VideoPreview.paintEvent

    def paint(preview, event):
        before = monotonic()
        original_paint(preview, event)
        lane = preview_lanes.get(id(preview))
        if lane is not None and profile.phase == "running" and not preview.image.isNull():
            if painted_versions.get(lane) != preview_versions[lane]:
                paints[lane].append((profile.running_epoch, before))
                painted_versions[lane] = preview_versions[lane]
            paint_costs[lane].append(1000 * (monotonic() - before))

    paint_patch = patch.object(VideoPreview, "paintEvent", paint)
    paint_patch.start()
    for lane in enabled:
        preview = panel.cards[lane]["preview"]
        preview_lanes[id(preview)] = lane
        original_frame = preview.set_frame

        def set_frame(frame, lane=lane, original=original_frame):
            if frame is not None:
                preview_versions[lane] += 1
            original(frame)
            if profile.phase == "running" and frame is not None:
                frames[lane].append((profile.running_epoch, monotonic()))

        preview.set_frame = set_frame

    def close(error=""):
        nonlocal failure, closed_at, stage
        failure = failure or error
        stage, closed_at = "closing", monotonic()
        window.close()

    def tick():
        nonlocal stage, stage_since, last_sample, last_progress, last_heartbeat, validation
        now = monotonic()
        if last_heartbeat is not None:
            interval = 1000 * (now - last_heartbeat)
            heartbeat_by_phase[profile.phase].append(interval)
            if profile.phase == "running":
                heartbeat.append(interval)
        last_heartbeat = now
        if stage == "closing":
            if now - closed_at > 20:
                application.quit()
            return
        try:
            if errors:
                raise RuntimeError("；".join(errors))
            if now - stage_since > 100:
                phase_code = {
                    "initializing": "idle",
                    "connecting": "connecting",
                    "testing": "running",
                    "checking": "saving",
                    "next_button": "finished",
                    "next": "ready",
                }.get(stage, "idle")
                raise RuntimeError("界面对照阶段等待超时：" + status_name(phase_code))
            if now - last_sample > 1:
                last_sample = now
                with lock:
                    state = dict(latest)
                sample = dict(
                    elapsed_seconds=now - started,
                    phase=state.get("phase"),
                    lanes=state.get("lanes", []),
                    stage=stage,
                )
                samples.append(sample)
                with (directory / "samples.jsonl").open("a", encoding="utf-8") as out:
                    out.write(json.dumps(sample, ensure_ascii=False, default=str) + "\n")
            if now - last_progress > 10:
                last_progress = now
                print(
                    f"桌面对照已运行 {now - started:.0f} 秒，已完成 {len(rounds)} 轮。", flush=True
                )
            if stage == "initializing" and window.state.get("initialized") and not window.jobs.busy:
                window.speech_enabled.blockSignals(True)
                window.speech_enabled.setChecked(False)
                window.speech_enabled.blockSignals(False)
                window.recording_enabled.blockSignals(True)
                window.recording_enabled.setChecked(True)
                window.recording_enabled.blockSignals(False)
                if args.page == "single":
                    window.navigation.setCurrentRow(0)
                    controller.command(
                        "connect",
                        source=next(iter(sources)),
                        device_name="本地录像单人基线",
                        device_key="desktop-single",
                    )
                else:
                    window.navigation.setCurrentRow(4)
                    panel._ensure_controller()
                    panel.controller.command(
                        "connect",
                        speech_enabled=False,
                        lanes=[
                            dict(
                                station_id=str(lane + 1),
                                source=source,
                                device_name=f"{lane + 1}号本地录像",
                                device_key=f"desktop-{lane}",
                            )
                            for lane, source in zip(enabled, sources)
                        ],
                    )
                stage, stage_since = "connecting", now
            elif stage in {"connecting", "next"} and panel.state.get("can_prepare"):
                if len(rounds) == args.rounds:
                    close()
                    return
                if not panel.prepare.isEnabled():
                    return
                # 一路和两路均在同一个素材时刻点击准备，避免把模型启动
                # 时间差误当成动作、计数或负载差异。每轮留足保存及换轮时间。
                target = args.prepare_at + len(rounds) * 75
                anchor_feed = feeds.get(enabled[0])
                if anchor_feed is not None and anchor_feed.latest is not None:
                    frame = anchor_feed.latest
                    media = float(frame.source_pts * frame.time_base)
                    if media < target:
                        return
                    if media > target + 1:
                        raise RuntimeError("模型或换轮未在预定素材时刻前就绪，不能用于公平对照。")
                offsets = [
                    dict(
                        lane=lane + 1,
                        source_pts=getattr(feed.latest, "source_pts", None),
                        time_base=str(getattr(feed.latest, "time_base", "")),
                    )
                    for lane, feed in feeds.items()
                    if feed.latest is not None
                ]
                source_offsets.append(offsets)
                for lane in enabled:
                    panel.cards[lane]["student_id"].setText(
                        f"界面对照-{len(rounds) + 1}-{lane + 1}"
                    )
                panel.prepare.click()
                stage, stage_since = "testing", now
            elif stage == "testing" and panel.state.get("can_next"):
                rows = list(panel.state["records"])
                validation = validation_pool.submit(
                    lambda: [support.check_record(row) for row in rows]
                )
                stage, stage_since = "checking", now
            elif stage == "checking" and validation.done():
                checks = validation.result()
                valid = len(checks) == args.lanes and all(
                    c["passed"] and c["record"]["count"] > 0 for c in checks
                )
                rounds.append(
                    dict(
                        round=len(rounds) + 1,
                        passed=valid,
                        checks=checks,
                        target_prepare_media_seconds=args.prepare_at + len(rounds) * 75,
                        source_offsets_at_prepare=source_offsets[-1],
                    )
                )
                if not valid:
                    raise RuntimeError("完整轮次、有效计数、录像保存或回看未通过。")
                panel.defer.click()
                stage, stage_since = "next_button", now
            elif stage == "next_button" and panel.next.isEnabled():
                panel.next.click()
                stage, stage_since = "next", now
        except Exception as error:
            close(str(error))

    timer = QTimer(window)
    timer.setTimerType(Qt.PreciseTimer)
    timer.setInterval(10)
    timer.timeout.connect(tick)
    timer.start()
    window.show()
    app_result = application.exec()
    timer.stop()
    validation_pool.shutdown(wait=True)
    paint_patch.stop()
    credential_patch.stop()
    resources = dict(
        window_closed=not window.isVisible(),
        sync_controller_thread_alive=controller is not None and controller._thread.is_alive(),
        station_threads_alive=[i for i, s in enumerate(stations) if s.is_alive],
        feed_threads_alive=[i for i, f in feeds.items() if f._thread.is_alive()],
        inference_threads_alive=[
            lane + 1
            for lane, workers in profile.workers.items()
            for worker in workers
            if worker._thread.is_alive()
        ],
        child_processes_alive=[c.pid for c in multiprocessing.active_children()],
    )
    clean = resources["window_closed"] and not any(
        resources[key]
        for key in (
            "sync_controller_thread_alive",
            "station_threads_alive",
            "feed_threads_alive",
            "inference_threads_alive",
            "child_processes_alive",
        )
    )
    rendered = all(len(paints[lane]) > 1 for lane in enabled) and len(heartbeat) > 1
    if not rendered and not failure:
        failure = "界面没有实际呈现新画面，不能用于流畅度对照。"
    result = dict(
        passed=not failure and clean and len(rounds) == args.rounds,
        error=failure,
        gui_rendering_verified=rendered,
        elapsed_seconds=monotonic() - started,
        lanes=args.lanes,
        page=args.page,
        decode_max_side=960 if args.page == "quad" else None,
        requested_rounds=args.rounds,
        qt_heartbeat_interval_ms=distribution(heartbeat),
        qt_heartbeat_by_phase_ms={
            phase: distribution(values) for phase, values in heartbeat_by_phase.items()
        },
        qt_heartbeat_lateness_ms=distribution([max(0, x - 10) for x in heartbeat]),
        previews={
            str(lane + 1): dict(
                set_frame=frame_metrics(frames[lane]),
                paint=frame_metrics(paints[lane]),
                paint_cost_ms=distribution(paint_costs[lane]),
            )
            for lane in enabled
        },
        inference={str(lane + 1): profile.summary(lane) for lane in enabled},
        commands=commands,
        rounds=rounds,
        actual_run_starts=run_starts,
        resources=resources,
        samples=samples,
        app_exit_code=app_result,
        videos=[str(p) for p in videos],
        target_prepare_media_seconds=[args.prepare_at + i * 75 for i in range(args.rounds)],
        limitations=[
            "真正单人页保留全尺寸解码及就位开测规则，与多人页960输入存在既有差异。"
            if args.page == "single"
            else "使用真实多人页面，单路隐藏其余机位；不是独立单人页面布局。",
            "使用本地素材及隔离记录库，没有连接现场摄像头或验证真人现场准确率。",
            "每个进程从素材开头开始，并在同一预定素材时刻点击准备；实际源PTS另行记录。",
        ],
    )
    with report_path.open("x", encoding="utf-8") as out:
        json.dump(result, out, ensure_ascii=False, indent=2)
    print("桌面对照报告已保存：" + str(report_path), flush=True)
    if failure:
        print("桌面对照未通过：" + failure, flush=True)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
