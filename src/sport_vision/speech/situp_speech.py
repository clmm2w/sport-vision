"""Play Chinese camera cues through local Windows or macOS speech synthesis."""

from shutil import which
from subprocess import DEVNULL, Popen, TimeoutExpired
import sys
from collections import deque
from time import monotonic

from sport_vision.speech.windows_speech import WindowsSpeech


class CameraSpeech:
    def __init__(self) -> None:
        self._windows = WindowsSpeech() if sys.platform == "win32" else None
        if self._windows is not None:
            return
        self._say = which("say")
        self._active: Popen[bytes] | None = None
        self._interrupted: list[Popen[bytes]] = []
        if self._say is None:
            self._warn_unavailable()

    def __enter__(self) -> "CameraSpeech":
        return self

    @property
    def busy(self) -> bool:
        if self._windows is not None:
            return self._windows.busy
        return self._active is not None and self._active.poll() is None

    @property
    def failed(self) -> bool:
        return self._windows.failed if self._windows is not None else self._say is None

    def wait(self, timeout: float = 10.0) -> None:
        """Allow a final result cue to finish before closing a short-lived runner."""
        if self._windows is not None:
            self._windows.wait(timeout)
            return
        if self._active is not None:
            try:
                self._active.wait(timeout=timeout)
            except TimeoutExpired:
                self._active.kill()

    def play(self, text: str) -> None:
        """Start a cue without waiting, replacing an older cue if necessary."""
        if self._windows is not None:
            self._windows.play(text)
            return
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

    def stop(self) -> None:
        """Cancel a correction without waiting or disposing the speech worker."""
        if self._windows is not None:
            self._windows.stop()
        elif self._active is not None:
            if self._active.poll() is None:
                self._active.kill()
                self._interrupted.append(self._active)
            self._active = None

    def play_countdown(self, text: str) -> None:
        if self._windows is not None:
            self._windows.play_countdown(text)
        else:
            self.play(text)

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        if self._windows is not None:
            self._windows.close()
            return
        for process in (*self._interrupted, self._active):
            if process is not None:
                if process.poll() is None:
                    process.kill()
                process.wait()

    def _warn_unavailable(self) -> None:
        self._say = None
        print("中文语音不可用，请检查 macOS 的“婷婷”系统声音。", file=sys.stderr)


class TestSpeech:
    """Finish control cues in order; coalesce counts and protect complete results."""

    def __init__(self, speech, *, countdown_seconds=5):
        self.speech = speech
        self._countdown_seconds = countdown_seconds
        self.pending = None
        self.protect_start = False
        self.finished = False
        self._controls = deque()
        self._current_kind = None
        self._countdown_next = None
        self._form_warned = False
        self._pullup_preparing = False

    def observe_form(self, result, *, running):
        """Announce one confirmed rejection until the next motion is armed."""
        if not running:
            self._form_warned = False
            return
        if (
            "已就位，请坐起" in result.phase
            or "已就位，请开始动作" in result.phase
            or "已记录动作" in result.phase
        ):
            self._form_warned = False
        confirmed = "本次不计" in result.phase or "本次动作未计入" in result.phase
        messages = {
            "手部离开头侧": "未抱头",
            "脚部明显抬起": "脚抬起",
            "臀部明显离垫": "臀离垫",
            "未躺平": "未躺平",
            "未坐起": "未坐起",
        }
        if confirmed and not self._form_warned:
            self._form_warned = True
            if result.issue in messages:
                self.event("form", messages[result.issue])

    @property
    def result_pending(self):
        return (self._current_kind == "finish" and bool(self.speech.busy)) or any(
            kind == "finish" for kind, _ in self._controls
        )

    @property
    def countdown_pending(self):
        return (self._current_kind == "countdown" and bool(self.speech.busy)) or any(
            kind == "countdown" for kind, _ in self._controls
        )

    @property
    def preparation_pending(self):
        kinds = ("countdown", "prompt")
        return (self._current_kind in kinds and bool(self.speech.busy)) or any(
            kind in kinds for kind, _ in self._controls
        )

    @property
    def pullup_prepare_pending(self):
        return self._pullup_preparing and self._current_kind == "prepare" and self.speech.busy

    def _queue_countdown(self, remaining):
        if self._countdown_next is None:
            if remaining <= 0:
                return
            self._countdown_next = self._countdown_seconds
        for second in range(self._countdown_next, max(1, remaining) - 1, -1):
            self._controls.append(("countdown", str(second)))
        self._countdown_next = min(self._countdown_next, max(0, remaining - 1))

    def event(self, kind, text):
        if kind == "finish":
            self.pending = None
            self.protect_start = False
            self.finished = True
            self._pullup_preparing = False
            self._countdown_next = None
            protected = self.result_pending
            self._controls.clear()
            if protected:
                self._controls.append(("finish", text))
            else:
                self._current_kind = "finish"
                self.speech.play(text)
        elif kind == "prepare":
            self._pullup_preparing = True
            self._controls.clear()
            self._current_kind = "prepare"
            getattr(self.speech, "play_countdown", self.speech.play)(text)
        elif kind == "cancel_prepare":
            self._pullup_preparing = False
            if self._current_kind == "prepare":
                self.speech.stop()
                self._current_kind = None
        elif kind == "start":
            self._form_warned = False
            self.finished = False
            self.pending = None
            self.protect_start = True
            if self._pullup_preparing:
                self._pullup_preparing = False
                self._current_kind = "start"
                self.speech.play(text)
            else:
                self._queue_countdown(0)
                self._countdown_next = None
                self._controls.append(("start", text))
                self.poll()
        elif kind == "count":
            if not self.finished:
                self.pending = text
                if self._current_kind == "form":
                    # Backend play replaces current audio without waiting.
                    self._current_kind = "count"
                    self.speech.play(text)
                    self.pending = None
        elif kind == "form":
            # Corrections are best effort: never queue behind scoring/control
            # cues, never replay stale feedback, and never block the camera.
            self.try_form(text)
        elif kind == "prompt":
            self.finished = False
            self._controls.append(("prompt", text))
            self.poll()
        elif kind == "countdown":
            self.finished = False
            self._queue_countdown(int(text))
            self.poll()

    def try_form(self, text: str) -> bool:
        """Return whether a live correction started, without queuing it."""
        if (
            self.finished
            or self.speech.busy
            or self._controls
            or self.pending is not None
            or getattr(self.speech, "failed", False)
        ):
            return False
        self._current_kind = "form"
        self.speech.play(text)
        return True

    def cancel_form(self) -> None:
        """Only corrections are interruptible here; protect start and results."""
        if self._current_kind == "form":
            self.speech.stop()
            self._current_kind = None

    def cancel_preparation(self) -> None:
        """Discard a cancelled round's countdown before its result is ready."""
        kinds = {"prompt", "countdown", "prepare", "start"}
        self._controls = deque((kind, text) for kind, text in self._controls if kind not in kinds)
        self._countdown_next = None
        self._pullup_preparing = False
        self.protect_start = False
        if self._current_kind in kinds:
            self.speech.stop()
            self._current_kind = None

    def poll(self):
        if self._current_kind is not None and self.speech.busy:
            return
        self.protect_start = False
        self._current_kind = None
        if self._controls:
            self._current_kind, text = self._controls.popleft()
            self.protect_start = self._current_kind == "start"
            if self._current_kind == "countdown":
                getattr(self.speech, "play_countdown", self.speech.play)(text)
            else:
                self.speech.play(text)
        elif self.pending is not None and not self.finished:
            self._current_kind = "count"
            self.speech.play(self.pending)
            self.pending = None

    def wait(self, timeout=30.0):
        """Drain protected results on exit, including a queued second result."""
        deadline = monotonic() + timeout
        while True:
            self.speech.wait(max(0, deadline - monotonic()))
            if not self._controls or self.speech.busy:
                return
            self.poll()
            if monotonic() >= deadline:
                return


def situp_result_announcement(count, started, status, *, review=False):
    """Speak the outcome and confirmed score without treating an aborted prep as zero."""
    status = {"retake_required": "retake", "not_ready": "not_ready"}.get(status, status)
    outcome = {
        "completed": "测试完成。",
        "review": "测试完成，需要复核。",
        "retake": "本次测试无效，请重新测试。",
        "equipment_interrupted": "设备中断或识别异常，测试未正常完成，请检查后重新测试。",
        "early_stop": "本轮测试提前结束。",
        "not_ready": "准备超时，请重新测试。",
        "storage_error": "成绩保存失败，请老师记录屏幕次数，检查存储后重启机位。",
    }.get(status, "测试结束。")
    score = (
        (
            f"本次完成{count}个仰卧起坐。"
            if status == "completed" and not review
            else f"本次已确认{count}个仰卧起坐。"
        )
        if started
        else "测试未开始，无成绩。"
    )
    suffix = "请老师复核成绩。" if review or status == "review" else ""
    return f"停止。{outcome}{score}{suffix}"
