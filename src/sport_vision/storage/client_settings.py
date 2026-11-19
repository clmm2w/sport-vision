"""可原子更新的客户端配置；密码留在系统凭据管理器。"""

from copy import deepcopy
import json
import os
from pathlib import Path
from tempfile import mkstemp
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from sport_vision.common.paths import CLIENT_DIR


def _defaults() -> dict[str, Any]:
    return {
        "devices": [],
        "last_device_id": "",
        "speech_enabled": True,
        "recording_enabled": True,
        "recording_dir": str(CLIENT_DIR / "attempts"),
        "bar_lines": {},
        "pullup_regions": {},
    }


def _without_credentials(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _without_credentials(item)
            for key, item in value.items()
            if str(key).lower() not in {"password", "passwd", "secret", "credentials"}
        }
    if isinstance(value, list):
        return [_without_credentials(item) for item in value]
    if isinstance(value, str) and "://" in value:
        try:
            parts = urlsplit(value)
            if "@" in parts.netloc:
                return urlunsplit(parts._replace(netloc=parts.netloc.rsplit("@", 1)[-1]))
        except ValueError:
            # Invalid connection strings must never bypass credential removal.
            scheme, remainder = value.split("://", 1)
            authority, separator, suffix = remainder.partition("/")
            return scheme + "://" + authority.rsplit("@", 1)[-1] + separator + suffix
    return deepcopy(value)


class ClientSettings:
    def __init__(self, path: Path) -> None:
        self.path = Path(path).resolve()

    @staticmethod
    def _validated(values: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(values, dict):
            raise ValueError("客户端配置格式不正确。")
        result = _defaults()
        result.update(_without_credentials(values))
        if not isinstance(result["devices"], list) or any(
            not isinstance(device, dict) for device in result["devices"]
        ):
            raise ValueError("常用设备配置格式不正确。")
        if not isinstance(result["bar_lines"], dict):
            raise ValueError("横杠标线配置格式不正确。")
        if not isinstance(result["pullup_regions"], dict):
            raise ValueError("引体向上测试区配置格式不正确。")
        if not isinstance(result["recording_dir"], str) or not result["recording_dir"].strip():
            raise ValueError("请选择录像保存位置。")
        for field in ("speech_enabled", "recording_enabled"):
            if not isinstance(result[field], bool):
                raise ValueError("语音和录像设置应为开关值。")
        return result

    def load(self) -> dict[str, Any]:
        if not self.path.exists():
            return _defaults()
        try:
            values = json.loads(self.path.read_text(encoding="utf-8-sig"))
        except (UnicodeError, json.JSONDecodeError) as error:
            raise ValueError("客户端配置无法读取，请检查配置文件。") from error
        return self._validated(values)

    def save(self, values: dict[str, Any]) -> None:
        values = self._validated(values)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, name = mkstemp(
            prefix=f".{self.path.name}.", suffix=".tmp", dir=self.path.parent
        )
        temporary = Path(name)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
                json.dump(values, stream, ensure_ascii=False, indent=2)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.path)
        finally:
            temporary.unlink(missing_ok=True)
