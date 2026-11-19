"""兼容原命令行入口；实现位于 sport_vision 包。"""

from sport_vision.camera.camera_feed import main


if __name__ == "__main__":
    raise SystemExit(main())
