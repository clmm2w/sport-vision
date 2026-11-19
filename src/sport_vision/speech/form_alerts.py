"""四路纠正提示的状态与公平调度，不启动声音或线程。"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, TypedDict

from sport_vision.exercises.situp_counter import CountResult

if TYPE_CHECKING:
    from sport_vision.speech.situp_speech import TestSpeech


class FormWarning(TypedDict):
    message: str
    episode: int
    captured_at: float


_MESSAGES = {
    "手部离开头侧": "未抱头",
    "脚部明显抬起": "脚抬起",
    "未躺平": "未躺平",
    "未坐起": "未坐起",
}


class FormFeedback:
    """保留当前确认状态；准备好下一次动作后可以再次提醒。"""

    def __init__(self) -> None:
        self.episode = 0
        self._ready = False
        self.current: FormWarning | None = None

    def observe(self, result: CountResult, *, running: bool, captured_at: float) -> None:
        self.current = None
        if not running:
            self._ready = False
            return
        ready = (
            "已就位，请坐起" in result.phase
            or "已就位，请开始动作" in result.phase
            or "已记录动作" in result.phase
        )
        if ready and not self._ready:
            self.episode += 1
        self._ready = ready
        confirmed = "本次不计" in result.phase or "本次动作未计入" in result.phase
        message = _MESSAGES.get(result.issue)
        if confirmed and message:
            self.current = dict(message=message, episode=self.episode, captured_at=captured_at)


@dataclass(frozen=True)
class LaneWarning:
    lane: int
    episode: int
    message: str


class LaneFormSpeech:
    """只调度仍有效的提示；轮流服务机位，同一动作同一问题只说一次。"""

    def __init__(self, *, interval: float = 1.5) -> None:
        self._interval = interval
        self._next_at = float("-inf")
        self._cursor = 0
        self._spoken: set[LaneWarning] = set()

    def poll(self, warnings: list[LaneWarning], cues: "TestSpeech", now: float) -> None:
        if now < self._next_at:
            return
        # There is no FIFO of old corrections. Recovery or stale observations
        # remove an unspoken correction immediately on the next poll.
        pending = sorted(warnings, key=lambda warning: (warning.lane - self._cursor) % 4)
        for warning in pending:
            if warning in self._spoken:
                continue
            if cues.try_form(f"{warning.lane + 1}号{warning.message}"):
                self._spoken.add(warning)
                self._cursor = (warning.lane + 1) % 4
                self._next_at = now + self._interval
            return
