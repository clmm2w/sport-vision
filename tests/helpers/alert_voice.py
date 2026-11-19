"""四路语音调度测试用的可控完成后端。"""


class AlertVoice:
    def __init__(self):
        self.busy = False
        self.failed = False
        self.spoken = []
        self.stops = 0

    def play(self, text):
        self.spoken.append(text)
        self.busy = True

    def stop(self):
        self.stops += 1
        self.busy = False

    def __exit__(self, *args):
        self.stop()


class TimedVoice:
    """模拟 Windows 常速数字超过一秒，倒数数字在一秒内完成。"""

    failed = False

    def __init__(self, clock):
        self.clock = clock
        self.until = 0
        self.spoken = []
        self.countdown = []

    @property
    def busy(self):
        return self.clock() < self.until

    def play(self, text):
        self.spoken.append(text)
        self.until = self.clock() + 1.15

    def play_countdown(self, text):
        self.countdown.append(text)
        self.spoken.append(text)
        self.until = self.clock() + 0.8

    def stop(self):
        self.until = 0

    def __exit__(self, *args):
        self.stop()
