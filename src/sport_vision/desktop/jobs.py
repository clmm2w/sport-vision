"""后台串行任务队列，结果统一由 Qt 主线程接收。"""

from collections.abc import Callable
from queue import Queue
from threading import Event, Thread
from typing import Any
from uuid import uuid4

from PySide6.QtCore import QObject, Qt, Signal, Slot


class BackgroundJobs(QObject):
    """避免数据库和解码器跨工作线程迁移，同时保证界面从不等待磁盘。"""

    completed = Signal(str, object, object)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.pending: dict[str, Callable] = {}
        self.tasks: Queue = Queue()
        self.working = Event()
        self.stopped = False
        self.completed.connect(self._complete, Qt.QueuedConnection)
        self.thread = Thread(target=self._run, name="客户端文件任务", daemon=True)
        self.thread.start()

    def submit(self, work: Callable[[], Any], done: Callable[[Any, Any], None]) -> None:
        if self.stopped:
            return
        token = uuid4().hex
        self.pending[token] = done
        self.tasks.put((token, work))

    def _run(self) -> None:
        while True:
            item = self.tasks.get()
            if item is None:
                return
            token, work = item
            self.working.set()
            try:
                value, error = work(), None
            except Exception as exception:
                value, error = None, exception
            self.completed.emit(token, value, error)
            self.working.clear()

    @Slot(str, object, object)
    def _complete(self, token: str, value: Any, error: Exception | None) -> None:
        callback = self.pending.pop(token, None)
        if callback is not None:
            callback(value, error)

    @property
    def busy(self) -> bool:
        return bool(self.pending) or self.working.is_set()

    def shutdown(self) -> None:
        """空闲后停止工作线程；不得在尚有调用结果未送达时销毁父窗口。"""
        if not self.stopped:
            self.stopped = True
            self.tasks.put(None)
            # 只在全部任务返回后调用；等待空闲线程退出，避免 Qt 对象先于信号发送者销毁。
            self.thread.join(timeout=0.2)
