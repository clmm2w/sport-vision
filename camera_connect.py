"""兼容原命令行入口；实现位于 sport_vision 包。"""

from sport_vision.cli.camera_connect import main


if __name__ == "__main__":
    raise SystemExit(main())
