"""下载经过哈希校验的显卡模型，已有模型文件不会被覆盖。"""

import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from sport_vision.common.paths import DEFAULT_MODEL
from sport_vision.common.ui_text import ChineseArgumentParser

COMMIT = "48b10fa505aeb51fbd127fc60a5c660040e823b7"
MODELS = {
    "pose_landmark_full.onnx": (
        "https://storage.googleapis.com/ailia-models/blazepose-fullbody/pose_landmark_full.onnx",
        "347593d498d779228495e9d3d19b0f5fd36ae94e38d56d12193a9a05559926e1",
    ),
    "person_detection_mediapipe_2023mar.onnx": (
        f"https://media.githubusercontent.com/media/opencv/opencv_zoo/{COMMIT}/models/person_detection_mediapipe/person_detection_mediapipe_2023mar.onnx",
        "47fd5599d6fa17608f03e0eb0ae230baa6e597d7e8a2c8199fe00abea55a701f",
    ),
}


def install_models(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for filename, (url, checksum) in MODELS.items():
        target = directory / filename
        if target.exists():
            if hashlib.sha256(target.read_bytes()).hexdigest() != checksum:
                raise ValueError(f"已有模型 {filename} 校验不符，已保留原文件，请另选模型目录。")
            print(f"已校验：{filename}")
            continue
        temporary = None
        try:
            digest = hashlib.sha256()
            with (
                urlopen(url, timeout=60) as response,
                NamedTemporaryFile(dir=directory, suffix=".download", delete=False) as stream,
            ):
                temporary = Path(stream.name)
                while chunk := response.read(1024 * 1024):
                    digest.update(chunk)
                    stream.write(chunk)
                stream.flush()
                os.fsync(stream.fileno())
            if digest.hexdigest() != checksum:
                raise ValueError(f"模型 {filename} 下载校验失败，未安装。")
            os.link(temporary, target)
            print(f"已安装：{filename}")
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


def main() -> int:
    parser = ChineseArgumentParser(description=__doc__)
    parser.add_argument(
        "--models-dir", type=Path, default=DEFAULT_MODEL.parent, help="模型保存目录"
    )
    args = parser.parse_args()
    try:
        install_models(args.models_dir)
    except Exception as error:
        parser.exit(1, f"显卡模型准备失败：{error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
