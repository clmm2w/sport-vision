"""集中解析模型与本地数据位置；切换工作目录不会改变默认保存位置。"""

import os
from pathlib import Path


def _application_root() -> Path:
    package = Path(__file__).resolve().parents[1]
    for candidate in package.parents:
        if (candidate / "src" / "sport_vision").resolve() == package and (
            candidate / "pyproject.toml"
        ).is_file():
            return candidate
    data_home = os.environ.get("LOCALAPPDATA") or os.environ.get("XDG_DATA_HOME")
    return (Path(data_home) if data_home else Path.home() / ".local" / "share") / "SportVision"


ROOT = _application_root()
DEFAULT_MODEL = ROOT / "models" / "pose_landmarker_full.task"
DEFAULT_FACE_MODEL = ROOT / "models" / "face_landmarker.task"
CLIENT_DIR = ROOT / "output" / "client"
JUMP_ROPE_DIR = ROOT / "output" / "jump-rope"
