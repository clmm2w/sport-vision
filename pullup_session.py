"""Pure, timestamp-driven pull-up scoring and hands-free test lifecycle."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class PullUpConfig:
    raise_seconds: float = 0.5
    ready_seconds: float = 0.8
    bottom_seconds: float = 0.2
    top_seconds: float = 0.1
    release_seconds: float = 0.8
    wait_seconds: float = 30.0
    result_seconds: float = 5.0
    leave_seconds: float = 2.0
    max_gap: float = 0.25
    identity_gap: float = 1.0
    coverage_seconds: float = 3.0
    straight_angle: float = 160.0
    grip_distance: float = 0.18
    release_distance: float = 0.25
    chin_margin: float = 0.03
    lift_distance: float = 0.15
    clearance_margin: float = 0.05
    swing_distance: float = 0.8
    bar_stable_seconds: float = 0.5
    bar_grace_seconds: float = 0.5
    visibility: float = 0.6
    min_shoulder_pixels: float = 45.0


@dataclass(frozen=True)
class Observation:
    present: bool = False
    valid: bool = False
    raised: bool = False
    hanging: bool = False
    bottom: bool = False
    top: bool = False
    released: bool = False
    issue: str = ""
    fatal: bool = False
    # Whether anyone occupies the locked athlete's test region (for result reset).
    occupied: bool = False
    unobservable: bool = False


class Hold:
    def __init__(self):
        self.since = None

    def reset(self):
        self.since = None

    def check(self, matches: bool, now: float, duration: float) -> bool:
        if not matches:
            self.reset()
            return False
        if self.since is None:
            self.since = now
        return now - self.since >= duration - 1e-9


class PullUpCounter:
    def __init__(self, config: PullUpConfig):
        self.config = config
        self.count = 0
        self.armed = False
        self.hold = Hold()
        self.phase = "Waiting for straight arms"

    def interrupt(self):
        self.armed = False
        self.hold.reset()
        self.phase = "Tracking interrupted - straighten arms again"

    def update(self, observation: Observation, now: float):
        if not observation.valid:
            self.interrupt()
            return
        if self.armed:
            self.phase = "Pull up - chin above bar"
            if self.hold.check(observation.top, now, self.config.top_seconds):
                self.count += 1
                self.armed = False
                self.hold.reset()
                self.phase = "Counted - straighten arms again"
        else:
            self.phase = "Waiting for straight arms"
            if self.hold.check(observation.bottom, now, self.config.bottom_seconds):
                self.armed = True
                self.hold.reset()
                self.phase = "Pull up - chin above bar"


class PullUpSession:
    def __init__(self, config: PullUpConfig | None = None):
        self.config = config or PullUpConfig()
        self.generation = 0
        self.reset()

    def reset(self):
        self.generation += 1
        self.phase = "waiting"
        self.counter = PullUpCounter(self.config)
        self.started_at = self.finished_at = self.prompt_at = None
        self.reason = ""
        self.reviews: list[str] = []
        self.feedback = "Raise one or both hands under the bar"
        self.events: list[tuple[str, str]] = []
        self._last_time = None
        self._raise_enabled = True
        self._raise = Hold()
        self._ready = Hold()
        self._release = Hold()
        self._leave = Hold()
        self._coverage = Hold()

    @property
    def count(self):
        return self.counter.count

    def elapsed(self, now):
        return 0.0 if self.started_at is None else max(0, (self.finished_at if self.finished_at is not None else now) - self.started_at)

    def review(self, reason):
        if reason and reason not in self.reviews:
            self.reviews.append(reason)

    def finish(self, now: float, reason: str = "manual"):
        if self.phase == "finished":
            return
        self.phase = "finished"
        self.finished_at = now
        self.reason = reason
        if reason in ("equipment_interrupted", "video_truncated"):
            self.review(reason)
        normal = reason == "released" and not self.reviews
        if self.started_at is None:
            text = "测试未开始，未生成成绩。"
        else:
            text = f"测试结束，{'本次完成' if normal else '已确认'}{self.count}个引体向上。"
        if self.reviews:
            text += "请老师复核。"
        self.events.append(("finish", text))

    def drain_events(self):
        events, self.events = self.events, []
        return events

    def update(self, observation: Observation, now: float, *, auto_reset=True):
        if not isfinite(now) or (self._last_time is not None and now <= self._last_time):
            raise ValueError("Frame timestamps must be finite and strictly increasing")
        gap = self._last_time is not None and now - self._last_time > self.config.max_gap
        self._last_time = now
        if gap:
            for timer in (self._raise, self._ready, self._release, self._leave):
                timer.reset()
            if self.phase == "running":
                self.counter.interrupt()
                self.review("Frame gap")
        if self.phase == "finished":
            absent = self._leave.check(not observation.occupied, now, self.config.leave_seconds)
            if auto_reset and absent and now - self.finished_at >= self.config.result_seconds:
                self.reset()
            return
        self.feedback = observation.issue
        if observation.fatal:
            self.review(observation.issue)
            self.counter.interrupt()
            self.finish(now, "tracking_interrupted")
            return
        if self.phase == "running":
            if observation.issue:
                self.review(observation.issue)
            insufficient_coverage = gap or (observation.unobservable and not observation.released)
            if self._coverage.check(insufficient_coverage, now, self.config.coverage_seconds):
                self.review("Scoring coverage persistently insufficient")
                self.counter.interrupt()
                self.finish(now, "tracking_interrupted")
                return
            # A release is measured independently of the face/elbows, but never on missing wrists.
            if self._release.check(observation.released, now, self.config.release_seconds):
                self.finish(now, "released")
                return
            previous = self.count
            self.counter.update(observation, now)
            if self.count != previous:
                self.events.append(("count", str(self.count)))
            return
        if not observation.present:
            self._raise.reset()
            self._ready.reset()
        if self._leave.check(not observation.occupied, now, self.config.leave_seconds):
            self.reset()
            return
        if observation.present and not observation.raised:
            self._raise_enabled = True
        if self.prompt_at is not None and now - self.prompt_at >= self.config.wait_seconds:
            self.phase = "waiting"
            self.prompt_at = None
            self._raise_enabled = False
            self._raise.reset()
            self._ready.reset()
            self.feedback = "Timed out - lower hand, then raise it again"
            return
        ready = observation.valid and observation.hanging and observation.bottom
        if self._ready.check(ready, now, self.config.ready_seconds):
            self.phase = "running"
            self.started_at = now
            self.counter.armed = True
            self.events.append(("start", "开始测试"))
            return
        if ready:
            self.phase = "confirming"
            self.feedback = "Confirming stable hang"
            return
        self.phase = "awaiting_bar" if self.prompt_at is not None else "waiting"
        if self.prompt_at is None and self._raise_enabled and self._raise.check(
            observation.present and observation.raised, now, self.config.raise_seconds
        ):
            self.prompt_at = now
            self._raise_enabled = False
            self.events.append(("prompt", "请运动员上杠"))
            self.phase = "awaiting_bar"
        if not self.feedback:
            self.feedback = "Please mount the bar" if self.prompt_at is not None else "Raise one or both hands under the bar"
