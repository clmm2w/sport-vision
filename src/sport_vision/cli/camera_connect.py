"""在本地连接窗口输入密码，连接海康网络摄像头。"""

from sport_vision.common.ui_text import ChineseArgumentParser
import os
from queue import Empty, Queue
import subprocess
import sys
from threading import Thread

from sport_vision.camera.camera_source import hikvision_url
from sport_vision.camera.camera_credentials import load_prefill_password


from sport_vision.common.paths import ROOT

CAMERA_ENV = "SPORT_VISION_CAMERA_URL"


def connection_failure_message(output):
    """Translate known probe failures without displaying URLs or passwords."""
    if isinstance(output, bytes):
        output = output.decode("utf-8", errors="replace")
    output = output.lower()
    if "401" in output or "unauthorized" in output:
        return "设备登录失败（RTSP 401）：请核对这台摄像头的用户名和密码。自动预填的默认密码不一定适用于该设备。"
    if "403" in output or "forbidden" in output:
        return "设备拒绝访问（RTSP 403）：请检查账号的视频流访问权限和设备访问限制。"
    if "already in use" in output or "占用" in output:
        return "摄像头已被本项目的另一个预览、测试或校准占用，请先关闭对应窗口。"
    if "connection refused" in output:
        return "设备拒绝连接：请检查 RTSP 端口是否正确以及设备是否启用 RTSP。"
    if any(
        text in output
        for text in ("timeout", "timed out", "no route", "network is unreachable", "超时")
    ):
        return "连接或读取画面超时：请检查摄像头网络、RTSP 端口和视频流状态。"
    return "未能读取摄像头画面：请检查 RTSP 通道、视频流设置和设备状态，也可尝试子码流。"


def main(argv=None):
    import tkinter as tk
    from tkinter import messagebox, ttk

    parser = ChineseArgumentParser(description=__doc__)
    parser.add_argument("--host", default="", help="iVMS 或 SADP 中显示的摄像头 IP 地址")
    args = parser.parse_args(argv)
    root = tk.Tk()
    root.title("体育视觉 · 海康网络摄像头")
    root.resizable(False, False)
    panel = ttk.Frame(root, padding=24)
    panel.grid()
    ttk.Label(panel, text="连接交换机上的海康摄像头", font=("Microsoft YaHei UI", 15)).grid(
        row=0, column=0, columnspan=2, sticky="w", pady=(0, 16)
    )
    values = {}
    show_password = tk.BooleanVar(value=False)
    for row, (key, label, default) in enumerate(
        [
            ("host", "摄像头 IP", args.host),
            ("port", "RTSP 端口", "554"),
            ("username", "设备用户名", "admin"),
            ("password", "设备密码", ""),
            ("channel", "通道编号", "1"),
            ("station", "体育馆机位", "mat-01"),
        ],
        1,
    ):
        ttk.Label(panel, text=label).grid(row=row, column=0, sticky="w", padx=(0, 18), pady=6)
        values[key] = tk.StringVar(value=default)
        if key == "password":
            password_row = ttk.Frame(panel)
            password_row.grid(row=row, column=1, sticky="ew", pady=6)
            password_row.columnconfigure(0, weight=1)
            entry = ttk.Entry(password_row, textvariable=values[key], width=22, show="●")
            entry.grid(row=0, column=0, sticky="ew")
            ttk.Checkbutton(
                password_row,
                text="显示密码",
                variable=show_password,
                command=lambda field=entry: field.configure(
                    show="" if show_password.get() else "●"
                ),
            ).grid(row=0, column=1, padx=(8, 0))
        else:
            entry = ttk.Entry(panel, textvariable=values[key], width=34)
            entry.grid(row=row, column=1, sticky="ew", pady=6)
        if key == ("password" if args.host else "host"):
            entry.focus_set()
    ttk.Label(panel, text="视频流").grid(row=7, column=0, sticky="w", pady=6)
    stream = ttk.Combobox(
        panel, values=("主码流（清晰）", "子码流（较低带宽）"), state="readonly", width=32
    )
    stream.current(0)
    stream.grid(row=7, column=1, pady=6)
    ttk.Label(panel, text="打开项目").grid(row=8, column=0, sticky="w", pady=6)
    mode = ttk.Combobox(
        panel,
        values=(
            "摄像头预览",
            "仰卧起坐（基本计数）",
            "引体向上",
            "体育馆自助试测",
            "仰卧起坐（录像复核试测）",
        ),
        state="readonly",
        width=32,
    )
    mode.current(0)
    mode.grid(row=8, column=1, pady=6)
    status = tk.StringVar(value="密码仅用于本次连接，不保存到文件。")

    def prefill_password(*_):
        try:
            saved = load_prefill_password(
                values["host"].get(), values["port"].get(), values["username"].get()
            )
        except OSError:
            saved = ""
            status.set("无法读取本机保存的密码，请手动输入设备密码。")
        else:
            status.set(
                "已从 Windows 凭据管理器预填设备密码。"
                if saved
                else "密码仅用于本次连接，不保存到文件。"
            )
        values["password"].set(saved)

    for key in ("host", "port", "username"):
        values[key].trace_add("write", prefill_password)
    prefill_password()
    ttk.Label(panel, textvariable=status, wraplength=400).grid(
        row=10, column=0, columnspan=2, sticky="w", pady=(12, 0)
    )
    ttk.Label(
        panel,
        text="仰卧起坐全画面计数，从准备阶段自动录像，无需框选。\n其他运动测试默认不录像；Q / Esc 退出。",
        foreground="#666666",
    ).grid(row=11, column=0, columnspan=2, sticky="w", pady=(8, 0))
    results = Queue()
    child = None
    speech_test = None
    testing_speech = False
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0

    def test_speech():
        nonlocal speech_test, testing_speech
        from sport_vision.speech.situp_speech import CameraSpeech

        if speech_test is None:
            speech_test = CameraSpeech()
        speech_test.play("语音播报测试。准备测试，五，四，三，二，一，开始。")
        testing_speech = True
        status.set("正在测试中文语音，请确认扬声器音量。")

    def verify(env, command):
        try:
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "sport_vision.camera.camera_feed",
                    "--camera",
                    "env:" + CAMERA_ENV,
                    "--check",
                ],
                env=env,
                capture_output=True,
                timeout=15,
                creationflags=flags,
            )
            reason = (
                ""
                if result.returncode == 0
                else connection_failure_message(result.stdout + result.stderr)
            )
            results.put((result.returncode == 0, env, command, reason))
        except subprocess.TimeoutExpired:
            results.put((False, env, command, "摄像头连接验证超时，请检查设备网络和视频流状态。"))
        except OSError:
            results.put((False, env, command, "无法启动摄像头连接检查，请检查本机 Python 环境。"))

    def connect():
        try:
            url = hikvision_url(
                *(values[key].get() for key in ("host", "port", "username", "password", "channel")),
                substream=stream.current() == 1,
            )
            station = values["station"].get().strip()
            if mode.current() == 3:
                import re

                if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,23}", station):
                    raise ValueError("机位编号应为 1–24 位英文字母、数字、下划线或短横线。")
            source = ["--camera", "env:" + CAMERA_ENV]
            commands = [
                ["sport_vision.camera.camera_feed", *source],
                ["sport_vision.cli.situp_demo", *source, "--record"],
                ["sport_vision.cli.pullup_demo", *source],
                ["sport_vision.cli.gym_station", "run", station, "--auto", *source],
                ["sport_vision.cli.situp_demo", *source, "--review-mode", "--record"],
            ]
            command = commands[mode.current()]
            needed = [] if mode.current() == 0 else [ROOT / "models" / "pose_landmarker_full.task"]
            if mode.current() == 2:
                needed.append(ROOT / "models" / "face_landmarker.task")
            if any(not path.is_file() for path in needed):
                raise ValueError(
                    "缺少运动识别模型，请按 README 安装模型后再试；摄像头预览无需模型。"
                )
            env = os.environ.copy()
            env["PYTHONIOENCODING"] = "utf-8"
            env[CAMERA_ENV] = url
            env["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
            button.state(["disabled"])
            status.set("正在验证摄像头连接，请稍候……")
            Thread(target=verify, args=(env, command), daemon=True).start()
        except ValueError as error:
            messagebox.showerror("请检查连接信息", str(error), parent=root)

    def poll():
        nonlocal child, testing_speech
        try:
            success, env, command, reason = results.get_nowait()
        except Empty:
            pass
        else:
            if success:
                try:
                    child = subprocess.Popen(
                        [sys.executable, "-m", command[0], *command[1:]],
                        env=env,
                        creationflags=flags,
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    status.set("连接验证成功，已打开项目窗口。")
                    values["password"].set("")
                except OSError:
                    button.state(["!disabled"])
                    status.set("启动失败，请检查 Python 环境。")
            else:
                button.state(["!disabled"])
                status.set(reason)
        if child is not None and child.poll() is not None:
            status.set(
                "项目窗口已关闭。"
                if child.returncode == 0
                else "项目运行失败，请用 README 中的命令查看错误。"
            )
            child = None
            button.state(["!disabled"])
            if not values["password"].get():
                prefill_password()
        if testing_speech and not speech_test.busy:
            testing_speech = False
            unavailable = (
                speech_test._windows._failed
                if speech_test._windows is not None
                else speech_test._say is None
            )
            status.set(
                "语音不可用，请检查系统中文语音及音频输出。" if unavailable else "语音测试已完成。"
            )
        root.after(150, poll)

    button = ttk.Button(panel, text="连接并打开", command=connect)
    button.grid(row=9, column=0, columnspan=2, sticky="ew", pady=(16, 0))
    ttk.Button(panel, text="测试语音", command=test_speech).grid(
        row=12, column=0, columnspan=2, sticky="ew", pady=(12, 0)
    )
    root.after(150, poll)
    try:
        root.mainloop()
    finally:
        if speech_test is not None:
            speech_test.__exit__(None, None, None)


if __name__ == "__main__":
    main()
