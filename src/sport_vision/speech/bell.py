"""一分钟到时的钟声；独立于语音、录像收尾和界面线程播放。"""

from collections.abc import Callable
from io import BytesIO
import logging
from math import exp, pi, sin
from struct import pack
from threading import Thread
import wave


def bell_wave() -> bytes:
    """生成带衰减泛音的钟声，避免依赖系统提示音或外部文件。"""
    rate, seconds = 22050, 1.4
    samples = bytearray()
    for index in range(round(rate * seconds)):
        t = index / rate
        tone = sum(
            amplitude * sin(2 * pi * frequency * t) * exp(-decay * t)
            for frequency, amplitude, decay in ((880, 0.6, 2.8), (2376, 0.25, 4.5), (4752, 0.1, 6))
        )
        envelope = min(1, t / 0.004, (seconds - t) / 0.03)
        samples.extend(pack("<h", round(30000 * tone * max(0, envelope))))
    output = BytesIO()
    with wave.open(output, "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(rate)
        stream.writeframes(samples)
    return output.getvalue()


def _play(wav: bytes) -> None:
    import winsound

    # 未设置 SND_ASYNC 即同步播放；Python 3.12 不导出 SND_SYNC 常量。
    winsound.PlaySound(wav, winsound.SND_MEMORY | winsound.SND_NODEFAULT)


class DeadlineBell:
    def __init__(self, *, player: Callable[[bytes], None] = _play) -> None:
        self._wav = bell_wave()
        self._player = player
        self._thread: Thread | None = None
        self.error = ""

    @property
    def busy(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def play(self) -> None:
        if self.busy:
            return
        self.error = ""
        self._thread = Thread(target=self._run, name="测试结束钟声", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            self._player(self._wav)
        except Exception:
            self.error = "结束钟声播放失败，请检查系统音量和音频输出。"
            logging.getLogger("sport_vision.client").exception(self.error)

    def close(self) -> None:
        # 钟声仅 1.4 秒；在控制线程等待，确保下一轮不会听到上一轮钟声。
        if self._thread is not None and self._thread.ident is not None:
            self._thread.join(timeout=2)
