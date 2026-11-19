"""Nonblocking Chinese speech using a persistent Windows System.Speech worker."""

import base64
from contextlib import ExitStack
from importlib.resources import as_file, files
import os
from shutil import which
import subprocess
import sys
from threading import Event, Lock, Thread


class WindowsSpeech:
    def __init__(self):
        self._process = None
        self._resources = ExitStack()
        self._generation = 0
        self._lock = Lock()
        self._idle = Event()
        self._idle.set()
        self._ready = Event()
        self._failed = False
        self._closed = False
        self._reader = None
        powershell = which("powershell.exe")
        if powershell is None:
            self._unavailable()
            return
        env = os.environ.copy()
        command = (
            "$ErrorActionPreference='Stop'; "
            "Add-Type -Path $env:SPORT_VISION_SPEECH_WORKER -ReferencedAssemblies System.Speech; "
            "[SportVisionSpeech]::Run()"
        )
        try:
            resource = files("sport_vision.resources").joinpath("windows_speech_worker.cs")
            env["SPORT_VISION_SPEECH_WORKER"] = str(
                self._resources.enter_context(as_file(resource))
            )
            self._process = subprocess.Popen(
                [powershell, "-NoLogo", "-NoProfile", "-NonInteractive", "-Command", command],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="ascii",
                env=env,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            self._reader = Thread(target=self._read_status, daemon=True)
            self._reader.start()
        except OSError:
            self._resources.close()
            self._unavailable()

    def _unavailable(self):
        if not self._failed:
            print("Windows 中文语音不可用，请检查已安装的中文声音及音频输出。", file=sys.stderr)
        self._failed = True
        self._idle.set()
        self._ready.set()

    def _read_status(self):
        try:
            for line in self._process.stdout:
                line = line.strip()
                with self._lock:
                    if line == "READY":
                        self._ready.set()
                    elif line == "ERROR" or line == f"ERROR:{self._generation}":
                        self._unavailable()
                    elif line == f"DONE:{self._generation}":
                        self._idle.set()
        finally:
            with self._lock:
                if not self._closed:
                    self._unavailable()

    @property
    def busy(self):
        return not self._idle.is_set()

    @property
    def failed(self) -> bool:
        return self._failed

    def play(self, text):
        if text:
            self._send(text)

    def play_countdown(self, text: str) -> None:
        # A normal Windows digit takes over one second, including its tail.
        # Keep each countdown cue within its one-second slot.
        if text:
            self._send(text, rate=4)

    def stop(self) -> None:
        self._send("")

    def _send(self, text: str, *, rate: int | None = None) -> None:
        if self._failed or self._closed:
            return
        encoded = base64.b64encode(text.encode("utf-8")).decode("ascii")
        with self._lock:
            self._generation += 1
            self._idle.clear()
            try:
                suffix = f"\t{rate}" if rate is not None else ""
                self._process.stdin.write(f"{self._generation}\t{encoded}{suffix}\n")
                self._process.stdin.flush()
            except (OSError, ValueError):
                self._unavailable()

    def wait(self, timeout=10.0):
        if not self._idle.wait(timeout):
            self.close()

    def close(self):
        with self._lock:
            self._closed = True
        if self._process is not None:
            try:
                self._process.stdin.close()
            except OSError:
                pass
            try:
                self._process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait(timeout=2)
            if self._reader is not None:
                self._reader.join(timeout=1)
            self._process.stdout.close()
        self._resources.close()
        self._idle.set()
