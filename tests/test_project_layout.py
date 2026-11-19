"""目录分层是可执行约定，运动规则不得反向依赖设备和界面适配。"""

import ast
from pathlib import Path
import unittest

from sport_vision.camera.camera_source import hikvision_url
from sport_vision.cli.camera_connect import hikvision_url as legacy_hikvision_url
from sport_vision.common.paths import ROOT


class ProjectDependenciesTests(unittest.TestCase):
    def test_exercise_rules_do_not_import_vision_cli_or_desktop(self):
        forbidden = tuple(f"sport_vision.{layer}" for layer in ("vision", "cli", "desktop"))
        violations = []
        for path in sorted((ROOT / "src" / "sport_vision" / "exercises").glob("*.py")):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.ImportFrom):
                    modules = [node.module or ""]
                elif isinstance(node, ast.Import):
                    modules = [alias.name for alias in node.names]
                else:
                    continue
                for module in modules:
                    if any(module == name or module.startswith(name + ".") for name in forbidden):
                        violations.append(f"{Path(path).name}:{node.lineno}: {module}")
        self.assertEqual(violations, [])

    def test_legacy_connection_adapter_reuses_shared_camera_url_function(self):
        self.assertIs(legacy_hikvision_url, hikvision_url)


if __name__ == "__main__":
    unittest.main()
