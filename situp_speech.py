"""Play Chinese camera cues through macOS speech synthesis."""

from shutil import which
from subprocess import DEVNULL, Popen, TimeoutExpired
import sys


class CameraSpeech:
    def __init__(self) -> None:
        self._say = which("say")
        self._active: Popen[bytes] | None = None
        self._interrupted: list[Popen[bytes]] = []
        if self._say is None:
            self._warn_unavailable()

    def __enter__(self) -> "CameraSpeech":
        return self

    @property
    def busy(self) -> bool:
        return self._active is not None and self._active.poll() is None

    def wait(self, timeout: float = 10.0) -> None:
        """Allow a final result cue to finish before closing a short-lived runner."""
        if self._active is not None:
            try:
                self._active.wait(timeout=timeout)
            except TimeoutExpired:
                self._active.kill()

    def play(self, text: str) -> None:
        """Start a cue without waiting, replacing an older cue if necessary."""
        if self._say is None:
            return

        self._interrupted = [process for process in self._interrupted if process.poll() is None]
        if self._active is not None:
            status = self._active.poll()
            if status is None:
                self._active.kill()
                self._interrupted.append(self._active)
            self._active = None
            if status not in (None, 0):
                self._warn_unavailable()
                return

        try:
            self._active = Popen(
                [self._say, "-v", "Tingting", "-r", "210", text],
                stdin=DEVNULL,
                stdout=DEVNULL,
                stderr=DEVNULL,
            )
        except OSError:
            self._warn_unavailable()

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        for process in (*self._interrupted, self._active):
            if process is not None:
                if process.poll() is None:
                    process.kill()
                process.wait()

    def _warn_unavailable(self) -> None:
        self._say = None
        print("Chinese speech is unavailable. Check macOS's Tingting system voice.", file=sys.stderr)


class TestSpeech:
    """Protect start cue; coalesce counts, and replace everything with final score."""
    def __init__(self, speech):
        self.speech = speech
        self.pending = None
        self.protect_start = False
        self.finished = False

    def event(self, kind, text):
        if kind == "finish":
            self.pending = None
            self.protect_start = False
            self.finished = True
            self.speech.play(text)
        elif kind == "start":
            self.finished = False
            self.pending = None
            self.protect_start = True
            self.speech.play(text)
        elif kind == "count":
            if not self.finished:
                self.pending = text
        elif kind == "prompt":
            self.finished = False
            self.speech.play(text)

    def poll(self):
        if not self.speech.busy:
            self.protect_start = False
        if self.pending is not None and not self.protect_start and not self.finished:
            self.speech.play(self.pending)
            self.pending = None

