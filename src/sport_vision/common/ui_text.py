"""用户界面的中文文字绘制、状态名称和命令行提示。"""

import argparse
from functools import lru_cache
import os
from pathlib import Path
import re
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont


EXERCISE_NAMES = {"situp": "仰卧起坐", "pullup": "引体向上", "jump_rope": "跳绳"}
STATUS_NAMES = {
    "idle": "待机",
    "prep": "准备中",
    "waiting": "等待就位",
    "awaiting_bar": "等待上杠",
    "confirming": "确认悬垂中",
    "running": "测试中",
    "finished": "测试结束",
    "completed": "测试完成",
    "early_stop": "提前结束",
    "manual": "手动结束",
    "released": "已下杠",
    "equipment_interrupted": "设备中断",
    "video_truncated": "录像提前结束",
    "tracking_interrupted": "跟踪中断",
    "retake_required": "需要重测",
    "not_ready": "就位超时",
    "review": "需要复核",
    "retake": "需要重测",
    "storage_error": "成绩保存失败",
    "prompt": "操作提示",
    "prepare": "预备",
    "start": "开始",
    "count": "计数",
    "finish": "结束",
    "none": "无",
    "connecting": "连接中",
    "ready": "已就绪",
    "saving": "正在保存",
    "error": "异常",
    "closed": "已关闭",
    "pending": "待人工确认",
    "roster_waiting": "待测",
    "roster_testing": "测试中",
    "confirmed": "已确认",
    "saved": "已保存",
    "failed": "保存失败",
    "disabled": "未开启",
    "recording": "录像中",
    "not_started": "未开始",
    "loading": "加载中",
    "cuda_decode": "显卡硬解",
    "software_decode": "CPU 解码",
}


def exercise_name(code: str) -> str:
    return EXERCISE_NAMES.get(code, code)


def status_name(value):
    """只在展示时转换状态码，保持存储和状态机接口兼容。"""
    return STATUS_NAMES.get(value, value)


@lru_cache(maxsize=32)
def chinese_font(size):
    candidates = [
        os.environ.get("SPORT_VISION_FONT", ""),
        str(Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/msyh.ttc"),
        str(Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/simhei.ttf"),
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Light.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return ImageFont.truetype(candidate, size)
    raise RuntimeError(
        "未找到中文字体，请安装微软雅黑、苹方或思源黑体，"
        "或将 SPORT_VISION_FONT 设置为中文字体文件路径。"
    )


def text_width(text, scale=0.5):
    return chinese_font(max(12, round(26 * scale))).getlength(str(text))


def wrap_text(text, width, scale=0.5):
    """按实际字宽换行，兼容没有空格的中文提示。"""
    return list(_wrapped_text(str(text), width, scale))


@lru_cache(maxsize=256)
def _wrapped_text(text, width, scale):
    font = chinese_font(max(12, round(26 * scale)))
    lines = []
    for paragraph in str(text).split("\n"):
        current = ""
        for char in paragraph:
            if current and font.getlength(current + char) > width:
                lines.append(current.rstrip())
                current = ""
            current += char
        lines.append(current.rstrip())
    return tuple(lines)


@lru_cache(maxsize=128)
def _text_mask(text, size, stroke):
    font = chinese_font(size)
    left, top, right, bottom = font.getbbox(text, anchor="ls", stroke_width=stroke)
    mask = Image.new("L", (right - left + 1, bottom - top + 1))
    ImageDraw.Draw(mask).text(
        (-left, -top), text, font=font, fill=255, anchor="ls", stroke_width=stroke, stroke_fill=255
    )
    return (left, top, right, bottom), np.asarray(mask)


def put_text(
    frame,
    text,
    origin,
    font_face=None,
    font_scale=0.5,
    color=(255, 255, 255),
    thickness=1,
    line_type=None,
):
    """使用中文字体原位绘制 OpenCV 图像，坐标沿用文字基线。

    仅转换文字覆盖的小区域，避免每条提示都复制完整摄像头画面。
    """
    text = str(text)
    if not text:
        return frame
    stroke = max(0, (thickness - 1) // 2)
    x, y = origin
    (left, top, right, bottom), mask = _text_mask(text, max(12, round(26 * font_scale)), stroke)
    height, width = frame.shape[:2]
    x1, y1 = max(0, x + left), max(0, y + top)
    x2, y2 = min(width, x + right + 1), min(height, y + bottom + 1)
    if x1 >= x2 or y1 >= y2:
        return frame
    patch = frame[y1:y2, x1:x2]
    alpha = mask[y1 - y - top : y2 - y - top, x1 - x - left : x2 - x - left].astype(np.uint16)
    if frame.ndim == 2:
        fill = color if isinstance(color, int) else color[0]
    else:
        alpha = alpha[:, :, None]
        fill = np.asarray(color, dtype=np.uint16)
    patch[:] = (patch.astype(np.uint16) * (255 - alpha) + fill * alpha + 127) // 255
    return frame


def _cli_message(message):
    replacements = {
        "usage: ": "用法：",
        "positional arguments:": "位置参数：",
        "options:": "可选参数：",
        "show this help message and exit": "显示帮助信息并退出",
        "the following arguments are required: ": "缺少必填参数：",
        "unrecognized arguments: ": "无法识别的参数：",
        "expected one argument": "需要一个参数值",
        "expected at least one argument": "至少需要一个参数值",
        "expected at most one argument": "最多允许一个参数值",
        "not allowed with argument ": "不能同时使用参数 ",
        "invalid choice: ": "无效选项：",
        "choose from ": "可选值：",
        "ambiguous option: ": "选项不明确：",
        "could match ": "可能匹配：",
    }
    for source, target in replacements.items():
        message = message.replace(source, target)
    message = re.sub(r"argument ([^:]+): ", r"参数 \1：", message)
    message = re.sub(r"invalid (\w+) value: ", r"无效的 \1 参数值：", message)
    message = message.replace("无效的 int 参数值", "无效的整数参数值")
    message = message.replace("无效的 float 参数值", "无效的数值参数值")
    return re.sub(r"expected (\d+) arguments", r"需要 \1 个参数值", message)


class ChineseArgumentParser(argparse.ArgumentParser):
    def format_help(self):
        return _cli_message(super().format_help())

    def format_usage(self):
        return _cli_message(super().format_usage())

    def error(self, message):
        self.print_usage(sys.stderr)
        self.exit(2, f"{self.prog}：错误：{_cli_message(message)}\n")
