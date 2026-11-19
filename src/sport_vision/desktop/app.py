"""桌面应用入口。"""

import multiprocessing
import sys


def main() -> int:
    """启动中文桌面客户端。"""
    multiprocessing.freeze_support()
    try:
        from PySide6.QtCore import QCoreApplication, QEvent
        from PySide6.QtGui import QFont
        from PySide6.QtWidgets import QApplication
    except ImportError:
        print(
            '缺少桌面组件，请在项目目录执行：python -m pip install -e ".[desktop]"。',
            file=sys.stderr,
        )
        return 1
    from sport_vision.desktop.window import StationWindow

    application = QApplication.instance() or QApplication(sys.argv)
    application.setApplicationName("体育视觉")
    application.setFont(QFont("Microsoft YaHei UI", 10))
    window = StationWindow()
    window.show()
    result = application.exec()
    window.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    return result
