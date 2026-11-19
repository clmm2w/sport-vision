from threading import Event


class BlockingCapture:
    def __init__(self, *, opened=True, block_release=False):
        self.opened = opened
        self.read_started = Event()
        self.allow_read = Event()
        self.release_started = Event()
        self.allow_release = Event()
        self.released = Event()
        self.block_release = block_release

    def isOpened(self):
        return self.opened

    def get(self, prop):
        return 50.0

    def read(self):
        self.read_started.set()
        self.allow_read.wait(5)
        return False, None

    def release(self):
        self.release_started.set()
        if self.block_release:
            self.allow_release.wait(5)
        self.released.set()
