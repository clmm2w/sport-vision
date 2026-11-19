"""客户端设置的原子更新与凭据隔离。"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from sport_vision.storage.client_settings import ClientSettings


class ClientSettingsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.directory / "settings.json"
        self.settings = ClientSettings(self.path)

    def test_defaults_are_independent_and_save_can_replace_existing_file(self) -> None:
        values = self.settings.load()
        values["devices"].append({"id": "one", "name": "单杠机位"})
        self.assertEqual(self.settings.load()["devices"], [])
        self.settings.save(values)
        values["speech_enabled"] = False
        self.settings.save(values)
        self.assertEqual(self.settings.load()["devices"][0]["name"], "单杠机位")
        self.assertFalse(self.settings.load()["speech_enabled"])
        self.assertNotIn("\\u5355", self.path.read_text(encoding="utf-8"))

    def test_passwords_and_rtsp_userinfo_never_reach_disk_and_input_is_not_modified(self) -> None:
        values = self.settings.load()
        values["devices"] = [
            {
                "id": "one",
                "username": "admin",
                "password": "保密密码",
                "url": "rtsp://admin:p%40ss@[::1]:554/Streaming/Channels/101",
                "nested": {"Password": "旧密码", "source": "rtsp://u:secret@192.168.1.2/path"},
            }
        ]
        self.settings.save(values)
        text = self.path.read_text(encoding="utf-8")
        for secret in ("保密密码", "旧密码", "p%40ss", "u:secret", "admin:"):
            self.assertNotIn(secret, text)
        loaded = self.settings.load()["devices"][0]
        self.assertEqual(loaded["url"], "rtsp://[::1]:554/Streaming/Channels/101")
        self.assertEqual(loaded["username"], "admin")
        self.assertEqual(values["devices"][0]["password"], "保密密码")

    def test_load_legacy_credentials_also_returns_only_sanitized_values(self) -> None:
        self.path.write_text(
            json.dumps(
                {"devices": [{"password": "old", "url": "rtsp://user:old@192.168.1.1/live"}]}
            ),
            encoding="utf-8",
        )
        loaded = self.settings.load()["devices"][0]
        self.assertNotIn("password", loaded)
        self.assertEqual(loaded["url"], "rtsp://192.168.1.1/live")

    def test_replace_failure_keeps_last_valid_settings_and_cleans_temporary(self) -> None:
        original = self.settings.load()
        self.settings.save(original)
        updated = dict(original, speech_enabled=False)
        with patch(
            "sport_vision.storage.client_settings.os.replace", side_effect=OSError("写入失败")
        ):
            with self.assertRaisesRegex(OSError, "写入失败"):
                self.settings.save(updated)
        self.assertEqual(self.settings.load(), original)
        self.assertEqual(list(self.directory.glob("*.tmp")), [])

    def test_invalid_settings_do_not_destroy_existing_file(self) -> None:
        original = self.settings.load()
        self.settings.save(original)
        for changed in ({"devices": {}}, {"recording_dir": ""}, {"speech_enabled": "false"}):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                self.settings.save(dict(original, **changed))
            self.assertEqual(self.settings.load(), original)

    def test_corrupt_configuration_is_not_silently_reset(self) -> None:
        self.path.write_text("{损坏", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "无法读取"):
            self.settings.load()
