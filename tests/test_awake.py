"""长时间录像的临时唤醒请求必须释放，不能永久改变电源配置。"""

import unittest
from unittest.mock import call, patch

from sport_vision.common.awake import keep_system_awake


class KeepSystemAwakeTests(unittest.TestCase):
    def test_recording_exception_restores_previous_thread_flags(self):
        with (
            patch("sport_vision.common.awake.os.name", "nt"),
            patch(
                "sport_vision.common.awake._set_execution_state", return_value=0x80000002
            ) as change,
        ):
            with self.assertRaisesRegex(RuntimeError, "测试中断"):
                with keep_system_awake() as active:
                    self.assertTrue(active)
                    raise RuntimeError("测试中断")
        self.assertEqual(change.call_args_list, [call(0x80000001), call(0x80000002)])

    def test_failed_request_reports_failure_without_overwriting_previous_state(self):
        with (
            patch("sport_vision.common.awake.os.name", "nt"),
            patch(
                "sport_vision.common.awake._set_execution_state", side_effect=OSError("拒绝请求")
            ) as change,
            self.assertLogs("sport_vision.client", level="WARNING"),
        ):
            with keep_system_awake() as active:
                self.assertFalse(active)
        change.assert_called_once_with(0x80000001)

    def test_other_platforms_do_not_call_windows_api(self):
        with (
            patch("sport_vision.common.awake.os.name", "posix"),
            patch("sport_vision.common.awake._set_execution_state") as change,
        ):
            with keep_system_awake() as active:
                self.assertFalse(active)
        change.assert_not_called()
