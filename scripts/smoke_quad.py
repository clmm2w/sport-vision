"""本地四路合成视频：真实解码、模型进程、分路录像、归档和退出检查。"""

import csv
import multiprocessing
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock
from time import monotonic

import av
import numpy as np

from sport_vision.application.controller import ControllerServices, StationController
from sport_vision.application.quad_controller import QuadController
from sport_vision.camera.camera_feed import CameraFeed
from sport_vision.camera.network_feed import read_network
from sport_vision.media.playback import VideoPlayback
from sport_vision.storage.client_records import ClientRecords
from sport_vision.common.ui_text import ChineseArgumentParser


def main() -> int:
    multiprocessing.freeze_support()
    parser = ChineseArgumentParser(description=__doc__)
    parser.add_argument("--fps", type=int, choices=(20, 50), default=50, help="合成视频帧率")
    parser.add_argument(
        "--require-gpu", action="store_true", help="要求四路均使用显卡，否则检查失败"
    )
    parser.add_argument(
        "--class-flow", action="store_true", help="追加五人名单、未就位重测队列和单人末组检查"
    )
    args = parser.parse_args()
    with TemporaryDirectory(prefix="sport-vision-quad-") as temporary:
        directory = Path(temporary)
        source = directory / "合成源.mp4"
        with av.open(str(source), "w") as output:
            stream = output.add_stream("libx264", rate=args.fps)
            stream.width, stream.height, stream.pix_fmt = 640, 360, "yuv420p"
            stream.options = {"preset": "ultrafast", "g": "10", "bf": "0"}
            for index in range(args.fps * (80 if args.class_flow else 40)):
                frame = av.VideoFrame.from_ndarray(
                    np.full((360, 640, 3), 40 + index % 20, np.uint8), format="bgr24"
                )
                for packet in stream.encode(frame):
                    output.mux(packet)
            for packet in stream.encode():
                output.mux(packet)

        class ReplayFeed(CameraFeed):
            def _read(self):
                read_network(self, source=source, realtime=True)

        state, errors, closed = {}, [], Event()
        lock = Lock()

        def receive(kind, value):
            nonlocal state
            if kind == "state":
                with lock:
                    state = value
            elif kind == "error":
                errors.append(value)
            elif kind == "closed":
                closed.set()

        def wait(predicate, timeout=25):
            deadline = monotonic() + timeout
            while monotonic() < deadline:
                with lock:
                    latest = state.copy()
                if predicate(latest):
                    return latest
                if closed.is_set():
                    break
                Event().wait(0.02)
            raise RuntimeError("四路检查超时：" + str(latest.get("feedback")) + "；".join(errors))

        controller = QuadController(
            receive,
            directory / "client",
            station_factory=lambda callback, **kw: StationController(
                callback, services=ControllerServices(feed=ReplayFeed), **kw
            ),
        )
        started = monotonic()
        try:
            controller.command(
                "connect",
                lanes=[
                    dict(
                        source=f"rtsp://quad-{i}.invalid/stream",
                        device_key=str(i),
                        device_name=f"{i + 1}号合成机位",
                    )
                    for i in range(4)
                ],
            )
            wait(lambda row: row.get("can_prepare"))
            print(f"四路真实模型与解码就绪，用时 {monotonic() - started:.2f} 秒。", flush=True)
            Event().wait(3)
            latest = wait(lambda row: row.get("can_prepare"))
            if args.require_gpu and not all(
                row.get("inference_backend", {}).get("provider") == "DmlExecutionProvider"
                for row in latest["lanes"]
            ):
                raise RuntimeError("四路未全部使用显卡推理。")
            print(
                "空画面识别吞吐："
                + " / ".join(f"{row['detection_fps']:.1f} 帧/秒" for row in latest["lanes"]),
                flush=True,
            )
            print(
                "实际接收帧率："
                + " / ".join(f"{row['receive_fps']:.1f} 帧/秒" for row in latest["lanes"]),
                flush=True,
            )
            print(
                "推理设备："
                + " / ".join(
                    row.get("inference_backend", {}).get("device", "未知")
                    for row in latest["lanes"]
                ),
                flush=True,
            )
            controller.command(
                "prepare",
                students=[dict(student_id=f"合成{i}") for i in range(4)],
                speech_enabled=False,
            )
            wait(lambda row: row.get("has_group"))
            waiting = wait(lambda row: row.get("phase") == "scheduled")
            if any(row.get("person_ready") for row in waiting["lanes"]):
                raise RuntimeError("空画面被误判为运动员就位。")
            Event().wait(1)
            controller.command("stop")
            final = wait(lambda row: row.get("can_next"))
            paths = []
            for record in final["records"]:
                if record["count"] is not None or record["video_error"] or not record["video_path"]:
                    raise RuntimeError("未开测归档或录像错误：" + str(record))
                paths.append(record["video_path"])
                with VideoPlayback(Path(record["video_path"])) as video:
                    video.seek(0)
            if len(set(paths)) != 4:
                raise RuntimeError("四路录像未独立保存。")
            controller.command("next")
            wait(lambda row: not row.get("has_group") and row.get("can_prepare"))
            controller.command(
                "prepare",
                students=[dict(student_id=f"复位{i}") for i in range(4)],
                speech_enabled=False,
            )
            wait(lambda row: row.get("phase") == "running")
            Event().wait(0.5)
            controller.command("reset")
            wait(lambda row: not row.get("has_group") and row.get("can_prepare"))
            all_records = ClientRecords(directory / "client" / "records.sqlite3").list_attempts()
            if len(all_records) != 8:
                raise RuntimeError("四路记录数量错误。")
            reset_records = [row for row in all_records if row["student_id"].startswith("复位")]
            if len(reset_records) != 4 or not all(
                row["count"] == 0
                and row["started_at"] is not None
                and row["video_path"]
                and not row["video_error"]
                and "老师复位，本轮中断" in row["review_reasons"]
                for row in reset_records
            ):
                raise RuntimeError("口令开测后复位未正确保留成绩或录像。")
            if args.class_flow:
                store = ClientRecords(directory / "client" / "records.sqlite3")
                originals = {row["attempt_id"]: row for row in all_records}
                roster_path = directory / "合成班级名单.csv"
                students = [(f"班级{i:03d}", f"合成同学{i}") for i in range(1, 6)]
                with roster_path.open("w", encoding="utf-8-sig", newline="") as output:
                    writer = csv.writer(output)
                    writer.writerow(["学生编号", "姓名"])
                    writer.writerows(students)
                controller.command("import_roster", path=str(roster_path), class_name="合成烟测班")
                selected = wait(
                    lambda row: (
                        (row.get("class_roster") or {}).get("class_name") == "合成烟测班"
                        and row.get("can_prepare")
                    )
                )
                class_id = selected["class_roster"]["class_id"]
                class_ids, class_paths = set(), set()
                for group_number, members in enumerate((students[:4], students[4:]), 1):
                    if group_number == 2:
                        # 倒数期间取消后原班学生必须进入重测队列，不能假确认0次
                        # 来制造完成进度；另建单人班验证末组空位与分路归档。
                        single_path = directory / "单人末组名单.csv"
                        with single_path.open("w", encoding="utf-8-sig", newline="") as output:
                            writer = csv.writer(output)
                            writer.writerow(["学生编号", "姓名"])
                            writer.writerows(members)
                        controller.command(
                            "import_roster", path=str(single_path), class_name="单人末组烟测班"
                        )
                        selected = wait(
                            lambda row: (
                                (row.get("class_roster") or {}).get("class_name")
                                == "单人末组烟测班"
                                and row.get("can_prepare")
                            )
                        )
                        class_id = selected["class_roster"]["class_id"]
                    ready = wait(lambda row: row.get("can_prepare"))
                    assigned = ready["assigned_students"]
                    if [(row["student_id"], row["student_name"]) for row in assigned] != members:
                        raise RuntimeError("班级自动分组未按名单顺序分配。")
                    if [row["active"] for row in ready["lanes"]] != [
                        lane < len(members) for lane in range(4)
                    ]:
                        raise RuntimeError("班级末组空机位状态错误。")
                    controller.command("prepare", speech_enabled=False)
                    wait(lambda row: row.get("phase") == "scheduled")
                    Event().wait(0.5)
                    controller.command("stop")
                    final = wait(lambda row: row.get("can_next"))
                    if len(final["records"]) != len(members):
                        raise RuntimeError("班级实际参测记录数量错误，空机位不应生成匿名记录。")
                    for record in final["records"]:
                        identity = record["student_id"], record["student_name"]
                        if (
                            identity not in members
                            or record["class_id"] != class_id
                            or record["attempt_id"] in class_ids
                            or record["count"] is not None
                            or record["started_at"] is not None
                            or record["video_error"]
                            or not record["video_path"]
                            or record["video_path"] in class_paths
                        ):
                            raise RuntimeError("班级身份、成绩或独立录像绑定错误：" + str(record))
                        class_ids.add(record["attempt_id"])
                        class_paths.add(record["video_path"])
                        with VideoPlayback(Path(record["video_path"])) as video:
                            if video.seek(0) is None:
                                raise RuntimeError("班级录像未能读取第一帧。")
                        store.review(
                            record["attempt_id"],
                            count=None,
                            note="合成录像在倒数期间取消，需重测",
                            decision="retake",
                        )
                    controller.command("next")
                    if group_number == 1:
                        next_state = wait(
                            lambda row: (
                                not row.get("has_group")
                                and row.get("can_prepare")
                                and (row.get("assigned_students") or [{}])[0].get("student_id")
                                == students[4][0]
                            )
                        )
                        roster = next_state["class_roster"]
                        if roster["completed"] != 0 or roster["retake"] != 4:
                            raise RuntimeError("未开测学生被错误记为完成，或未进入重测队列。")
                    else:
                        pending = wait(
                            lambda row: (
                                not row.get("has_group")
                                and row.get("can_prepare")
                                and (row.get("class_roster") or {}).get("retake") == 1
                            )
                        )
                        if not pending["can_prepare"] or pending["class_roster"]["completed"] != 0:
                            raise RuntimeError("单人未开测记录未保持待重测状态。")
                records_after = store.list_attempts()
                class_records = [row for row in records_after if row["attempt_id"] in class_ids]
                if (
                    len(records_after) != 13
                    or len(class_records) != 5
                    or {row["student_id"] for row in class_records} != {sid for sid, _ in students}
                    or len(class_ids) != 5
                    or len(class_paths) != 5
                    or any(store.get(attempt_id) != row for attempt_id, row in originals.items())
                ):
                    raise RuntimeError("班级归档数量、身份唯一性或原有八条记录保留检查失败。")
                print(
                    "五人名单导入、倒数取消重测队列、连续换组、单人末组和五份独立录像回放检查通过。",
                    flush=True,
                )
        finally:
            controller.close()
            if not closed.wait(30):
                raise RuntimeError("四路后台未完成退出。")
            controller._thread.join(timeout=2)
        if multiprocessing.active_children():
            raise RuntimeError("退出后仍有识别工作进程。")
        if errors:
            raise RuntimeError("；".join(errors))
        print("四路准备录像、缺位口令开测、取消归档、回放、复位保留和进程清理通过。", flush=True)
        print("本检查使用无运动员的合成视频，不代表四人现场的识别速度或计数准确度。", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
