"""Saved device passwords are isolated by host, port and account."""

import os
import unittest
from unittest.mock import patch
from uuid import uuid4

from sport_vision.camera.camera_credentials import (
    DEFAULT_CAMERA,
    delete_camera_password,
    load_camera_password,
    load_prefill_password,
    save_camera_password,
)


class CameraPasswordPrefillTests(unittest.TestCase):
    def test_each_new_host_uses_the_shared_default_for_its_account(self):
        with patch(
            "sport_vision.camera.camera_credentials.load_camera_password",
            side_effect=["", "shared-test"],
        ) as load:
            self.assertEqual(load_prefill_password("192.168.11.82"), "shared-test")
            self.assertEqual(load.call_args_list[0].args, ("192.168.11.82", 554, "admin"))
            self.assertEqual(load.call_args_list[1].args, (DEFAULT_CAMERA, 554, "admin"))

    def test_device_specific_password_takes_priority(self):
        with patch(
            "sport_vision.camera.camera_credentials.load_camera_password",
            return_value="device-test",
        ) as load:
            self.assertEqual(
                load_prefill_password("192.168.11.83", 8554, "operator"), "device-test"
            )
            load.assert_called_once_with("192.168.11.83", 8554, "operator")

    def test_missing_default_and_blank_host_leave_field_empty(self):
        with patch(
            "sport_vision.camera.camera_credentials.load_camera_password", return_value=""
        ) as load:
            self.assertEqual(load_prefill_password("192.168.11.84"), "")
            load.reset_mock()
            self.assertEqual(load_prefill_password("  "), "")
            load.assert_not_called()


@unittest.skipUnless(os.name == "nt", "Requires Windows Credential Manager")
class CameraCredentialTests(unittest.TestCase):
    def setUp(self):
        self.host = f"sport-vision-test-{uuid4().hex}.invalid"
        self.addCleanup(delete_camera_password, self.host)

    def test_roundtrip_update_and_delete_without_a_project_file(self):
        self.assertEqual(load_camera_password(self.host), "")
        save_camera_password(self.host, "test-密码-@:#")
        self.assertEqual(load_camera_password(self.host.upper()), "test-密码-@:#")
        self.assertEqual(load_camera_password(self.host, username="other"), "")
        self.assertEqual(load_camera_password(self.host, port=8554), "")
        save_camera_password(self.host, "updated-test-value")
        self.assertEqual(load_camera_password(self.host), "updated-test-value")
        delete_camera_password(self.host)
        self.assertEqual(load_camera_password(self.host), "")


if __name__ == "__main__":
    unittest.main()
