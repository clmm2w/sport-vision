"""中文提示的字体、换行、状态展示和参数错误回归检查。"""

from contextlib import redirect_stderr
from io import StringIO
import unittest
from PIL import Image, ImageDraw

import numpy as np

from sport_vision.common.ui_text import (
    ChineseArgumentParser,
    chinese_font,
    put_text,
    status_name,
    text_width,
    wrap_text,
)


class ChineseTextTests(unittest.TestCase):
    def test_cached_glyphs_match_pillow_with_stroke_and_clipping(self):
        rng = np.random.default_rng(4)
        for origin in ((8, 40), (-20, 15), (180, 88)):
            frame = rng.integers(0, 256, (90, 240, 3), dtype=np.uint8)
            expected = Image.fromarray(frame[:, :, ::-1].copy())
            ImageDraw.Draw(expected).text(
                origin,
                "准备完成：12次",
                font=chinese_font(26),
                fill=(255, 200, 20),
                anchor="ls",
                stroke_width=2,
                stroke_fill=(255, 200, 20),
            )
            put_text(
                frame, "准备完成：12次", origin, font_scale=1, color=(20, 200, 255), thickness=5
            )
            self.assertTrue(np.array_equal(frame, np.asarray(expected)[:, :, ::-1]))

    def test_cached_wrapping_does_not_share_mutable_lists(self):
        original = wrap_text("准备完成，请开始测试", 80)
        changed = wrap_text("准备完成，请开始测试", 80)
        changed.clear()
        self.assertEqual(wrap_text("准备完成，请开始测试", 80), original)

    def test_chinese_font_has_distinct_glyphs_instead_of_question_marks(self):
        font = chinese_font(24)
        self.assertNotEqual(bytes(font.getmask("准备")), bytes(font.getmask("??")))
        self.assertNotEqual(bytes(font.getmask("准")), bytes(font.getmask("备")))

    def test_draw_changes_only_a_visible_region_in_bgr_and_grayscale(self):
        for shape, color in (((90, 240, 3), (20, 200, 255)), ((90, 240), 255)):
            with self.subTest(shape=shape):
                frame = np.zeros(shape, dtype=np.uint8)
                self.assertIs(put_text(frame, "测试完成：12次", (8, 30), color=color), frame)
                self.assertTrue(frame[:40].any())
                self.assertFalse(frame[40:].any())
                put_text(frame, "边缘文字", (-20, 89), color=color)

    def test_long_chinese_prompt_wraps_to_real_font_width(self):
        text = "复核试测：仅记录观察到的动作数，不作为正式成绩"
        lines = wrap_text(text, 120)
        self.assertGreater(len(lines), 1)
        self.assertEqual("".join(lines), text)
        self.assertTrue(all(text_width(line) <= 120 for line in lines))

    def test_internal_codes_display_in_chinese(self):
        self.assertEqual(status_name("equipment_interrupted"), "设备中断")
        self.assertEqual(status_name("awaiting_bar"), "等待上杠")
        for code, expected in (
            ("connecting", "连接中"),
            ("ready", "已就绪"),
            ("saving", "正在保存"),
            ("error", "异常"),
            ("closed", "已关闭"),
            ("pending", "待人工确认"),
            ("confirmed", "已确认"),
            ("saved", "已保存"),
            ("failed", "保存失败"),
            ("disabled", "未开启"),
            ("recording", "录像中"),
            ("not_started", "未开始"),
            ("loading", "加载中"),
        ):
            self.assertEqual(status_name(code), expected)

    def test_help_and_invalid_parameter_are_chinese(self):
        parser = ChineseArgumentParser(prog="体育测试")
        parser.add_argument("--seconds", type=int, help="测试秒数")
        help_text = parser.format_help()
        self.assertIn("用法：", help_text)
        self.assertIn("显示帮助信息并退出", help_text)
        self.assertNotIn("options:", help_text)
        output = StringIO()
        with redirect_stderr(output), self.assertRaises(SystemExit):
            parser.parse_args(["--seconds", "abc"])
        self.assertIn("错误：参数 --seconds", output.getvalue())
        self.assertNotIn("invalid", output.getvalue())

    def test_subcommand_errors_are_chinese(self):
        parser = ChineseArgumentParser(prog="体育测试")
        commands = parser.add_subparsers(dest="command", required=True)
        commands.add_parser("run", help="开始测试")
        output = StringIO()
        with redirect_stderr(output), self.assertRaises(SystemExit):
            parser.parse_args(["unknown"])
        self.assertIn("无效选项", output.getvalue())
        self.assertNotIn("choose from", output.getvalue())


if __name__ == "__main__":
    unittest.main()
