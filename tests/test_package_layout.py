"""验证安装后的包、旧入口与辅助资源不依赖当前工作目录。"""

from importlib.resources import files
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from sport_vision.common.paths import CLIENT_DIR, DEFAULT_FACE_MODEL, DEFAULT_MODEL, ROOT


class PackageLayoutTests(unittest.TestCase):
    def test_source_defaults_preserve_existing_models_and_data_locations(self):
        self.assertEqual(ROOT, Path(__file__).resolve().parents[1])
        self.assertEqual(DEFAULT_MODEL, ROOT / "models" / "pose_landmarker_full.task")
        self.assertEqual(DEFAULT_FACE_MODEL, ROOT / "models" / "face_landmarker.task")
        self.assertEqual(CLIENT_DIR, ROOT / "output" / "client")

    def test_speech_worker_and_marker_image_are_available_as_package_resources(self):
        resources = files("sport_vision.resources")
        self.assertIn(
            "SportVisionSpeech",
            resources.joinpath("windows_speech_worker.cs").read_text(encoding="utf-8"),
        )
        self.assertEqual(resources.joinpath("markers.png").read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

    def test_model_workers_do_not_import_cli_or_desktop_modules(self):
        script = """
import sys
import sport_vision.vision.pose_worker
import sport_vision.vision.pullup_worker
import sport_vision.vision.pullup_vision
assert not any(name.startswith(('sport_vision.cli', 'sport_vision.desktop', 'PySide6')) for name in sys.modules)
"""
        with TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, "-X", "utf8", "-c", script],
                cwd=directory,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=20,
            )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_all_five_legacy_entrypoints_show_chinese_help_from_another_directory(self):
        with TemporaryDirectory() as directory:
            for name in (
                "camera_connect.py",
                "camera_feed.py",
                "situp_demo.py",
                "pullup_demo.py",
                "gym_station.py",
            ):
                with self.subTest(entrypoint=name):
                    result = subprocess.run(
                        [sys.executable, "-X", "utf8", str(ROOT / name), "--help"],
                        cwd=directory,
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        timeout=20,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn("用法：", result.stdout)


if __name__ == "__main__":
    unittest.main()
