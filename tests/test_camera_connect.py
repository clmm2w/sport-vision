"""The connection window explains probe failures without echoing credentials."""

import unittest

from sport_vision.cli.camera_connect import connection_failure_message


class ConnectionFailureTests(unittest.TestCase):
    def test_rtsp_login_rejection_is_not_presented_as_a_network_failure(self):
        message = connection_failure_message(b"method DESCRIBE failed: 401 Unauthorized")
        self.assertIn("401", message)
        self.assertIn("用户名和密码", message)
        self.assertNotIn("网络", message)

    def test_permission_reservation_and_timeout_have_distinct_messages(self):
        self.assertIn("权限", connection_failure_message("403 Forbidden"))
        self.assertIn("占用", connection_failure_message("Camera is already in use"))
        self.assertIn("超时", connection_failure_message("摄像头画面读取超时"))
        self.assertIn("端口", connection_failure_message("Connection refused"))

    def test_raw_backend_output_is_never_shown(self):
        for output in ("401 Unauthorized", "decoder error", "Connection refused"):
            message = connection_failure_message(
                "rtsp://admin:test-sensitive-value@camera/ " + output
            )
            self.assertNotIn("test-sensitive-value", message)
            self.assertNotIn("rtsp://", message)


if __name__ == "__main__":
    unittest.main()
