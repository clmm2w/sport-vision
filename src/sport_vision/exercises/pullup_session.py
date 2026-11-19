"""Pure, timestamp-driven pull-up scoring and hands-free test lifecycle."""

from dataclasses import dataclass
from math import isfinite


RAISE_PROMPT = "请在横杠下站稳，举手高过头顶并保持半秒"
GRIP_PROMPT = "请双手正握横杠，伸直双臂悬垂"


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
    visibility: float = 0.6
    min_shoulder_pixels: float = 45.0
    preparation_seconds: float = 0.5
    preparation_limit: float = 1.0


@dataclass(frozen=True)
class Observation:
    present: bool = False
    valid: bool = False
    raised: bool = False
    # Start evidence is independent of the scoring bottom and face landmarks.
    hanging: bool = False
    bottom: bool = False
    top: bool = False
    released: bool = False
    issue: str = ""
    fatal: bool = False
    # Whether anyone occupies the locked athlete's test region (for result reset).
    occupied: bool = False
    unobservable: bool = False
    target_id: int | None = None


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
        self.phase = "等待双臂伸直"

    def interrupt(self):
        self.armed = False
        self.hold.reset()
        self.phase = "跟踪中断，请重新伸直双臂"

    def update(self, observation: Observation, now: float):
        if not observation.valid:
            self.interrupt()
            return
        if self.armed:
            self.phase = "请向上拉起，使下巴超过横杠"
            if self.hold.check(observation.top, now, self.config.top_seconds):
                self.count += 1
                self.armed = False
                self.hold.reset()
                self.phase = "已计数，请重新伸直双臂"
        else:
            self.phase = "等待双臂伸直"
            if self.hold.check(observation.bottom, now, self.config.bottom_seconds):
                self.armed = True
                self.hold.reset()
                self.phase = "请向上拉起，使下巴超过横杠"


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
        self.feedback = RAISE_PROMPT
        self.events: list[tuple[str, str]] = []
        self._last_time = None
        self._tracking_blocked = False
        self._raise_enabled = True
        self._candidate_id = self._target_id = None
        self._prepared_at = self._preparation_observed_at = None
        self._initial_armed = False
        self._raise = Hold()
        self._ready = Hold()
        self._initial_bottom = Hold()
        self._release = Hold()
        self._leave = Hold()
        self._coverage = Hold()

    @property
    def count(self):
        return self.counter.count

    def elapsed(self, now):
        return (
            0.0
            if self.started_at is None
            else max(
                0, (self.finished_at if self.finished_at is not None else now) - self.started_at
            )
        )

    def review(self, reason):
        if reason and reason not in self.reviews:
            self.reviews.append(reason)

    def finish(self, now: float, reason: str = "manual"):
        if self.phase == "finished":
            return
        self._cancel_preparation(announce=False)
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
        text += {
            "manual": "本轮测试提前结束。",
            "equipment_interrupted": "设备中断，请检查后重新测试。",
            "video_truncated": "录像提前结束，无法确认完整测试过程。",
            "tracking_interrupted": "人员或姿态跟踪异常，本次测试无效，请重新测试。",
        }.get(reason, "")
        self.events.append(("finish", text))

    def drain_events(self):
        events, self.events = self.events, []
        return events

    def _cancel_preparation(self, *, announce=True):
        if self._prepared_at is not None and announce:
            self.events.append(("cancel_prepare", ""))
        self._prepared_at = self._preparation_observed_at = None
        self._initial_armed = False
        self._ready.reset()
        self._initial_bottom.reset()

    def interrupt_preparation(self) -> None:
        if self.phase == "confirming":
            self._cancel_preparation()
            self.phase = "awaiting_bar"
            self.feedback = "请保持直臂悬垂，等待确认"
        self._raise.reset()

    def advance_preparation(self, now: float, *, speech_pending: bool = False) -> bool:
        if self._prepared_at is None:
            return False
        elapsed = now - self._prepared_at + 1e-9
        if elapsed < self.config.preparation_seconds:
            return False
        if now - self._preparation_observed_at > self.config.max_gap + 1e-9:
            if elapsed >= self.config.preparation_limit:
                self.interrupt_preparation()
            return False
        if speech_pending and elapsed < self.config.preparation_limit:
            return False
        self.counter.armed = self._initial_armed
        self._cancel_preparation(announce=False)
        self.phase = "running"
        self.started_at = now
        self.feedback = "开始"
        self.events.append(("start", "开始"))
        return True

    def update(self, observation: Observation, now: float, *, auto_reset=True, cue_now=None):
        if not isfinite(now):
            raise ValueError("画面时间戳必须为有限数值，且严格递增")
        if self.phase == "running" and now < self.started_at:
            return
        if self._last_time is not None and now <= self._last_time:
            raise ValueError("画面时间戳必须为有限数值，且严格递增")
        previous = self._last_time
        if self.phase == "running":
            previous = max(previous, self.started_at)
        gap = previous is not None and now - previous > self.config.max_gap + 1e-9
        self._last_time = now
        if gap:
            for timer in (self._raise, self._release, self._leave):
                timer.reset()
            self._cancel_preparation()
            if self.phase == "running":
                self.counter.interrupt()
                self.review("画面间隔过长")
        if self.phase == "finished":
            absent = self._leave.check(not observation.occupied, now, self.config.leave_seconds)
            if auto_reset and absent and now - self.finished_at >= self.config.result_seconds:
                self.reset()
            return
        self.feedback = observation.issue
        same_target = self._target_id is None or observation.target_id == self._target_id
        if observation.fatal:
            if self.phase == "running":
                self.review(observation.issue)
                self._tracking_blocked = True
            else:
                self._cancel_preparation()
                self._raise.reset()
        if self.phase == "running":
            if not self.feedback and now - self.started_at < self.config.preparation_seconds:
                self.feedback = "开始"
            if not same_target and observation.target_id is not None:
                self.review("运动员身份不确定")
                self._tracking_blocked = True
            if observation.issue:
                self.review(observation.issue)
            insufficient_coverage = gap or (observation.unobservable and not observation.released)
            if self._coverage.check(insufficient_coverage, now, self.config.coverage_seconds):
                self.review("持续缺少可用于计数的画面")
                self.counter.interrupt()
            if self._tracking_blocked or not same_target:
                self.counter.interrupt()
                self._release.reset()
                if self._tracking_blocked:
                    self.feedback = "人员跟踪异常，计时继续，请老师复核或结束本轮"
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
        if auto_reset and self._leave.check(
            not observation.occupied, now, self.config.leave_seconds
        ):
            self._cancel_preparation()
            events = self.drain_events()
            self.reset()
            self.events.extend(events)
            return
        if observation.present and not observation.raised:
            self._raise_enabled = True
        if self.prompt_at is not None and now - self.prompt_at >= self.config.wait_seconds:
            self.phase = "waiting"
            self.prompt_at = None
            self._target_id = None
            self._raise_enabled = False
            self._raise.reset()
            self._cancel_preparation()
            self.feedback = "等待超时，请先放下手再重新举手"
            return
        cue_now = now if cue_now is None else cue_now
        fresh = cue_now - now <= self.config.max_gap + 1e-9
        ready = (
            self.prompt_at is not None
            and same_target
            and fresh
            and not observation.fatal
            and not observation.released
            and not observation.top
            and observation.hanging
        )
        if ready:
            if self._initial_bottom.check(
                observation.valid and observation.bottom, now, self.config.bottom_seconds
            ):
                self._initial_armed = True
            elif not observation.valid:
                self._initial_armed = False
            if self._ready.check(True, now, self.config.ready_seconds):
                self._preparation_observed_at = now
                if self._prepared_at is None:
                    self._prepared_at = cue_now
                    self.events.append(("prepare", "预备"))
            self.phase = "confirming"
            self.feedback = "预备" if self._prepared_at is not None else "正在确认稳定悬垂"
            return
        self._cancel_preparation()
        self.phase = "awaiting_bar" if self.prompt_at is not None else "waiting"
        if self._candidate_id != observation.target_id:
            self._raise.reset()
            self._candidate_id = observation.target_id
        if (
            self.prompt_at is None
            and self._raise_enabled
            and self._raise.check(
                fresh
                and same_target
                and not observation.fatal
                and observation.present
                and observation.raised,
                now,
                self.config.raise_seconds,
            )
        ):
            self.prompt_at = now
            self._target_id = observation.target_id
            self._raise_enabled = False
            self.events.append(("prompt", GRIP_PROMPT))
            self.feedback = GRIP_PROMPT
            self.phase = "awaiting_bar"
        if not self.feedback:
            if observation.present and not same_target:
                self.feedback = "请原考生回到测试区，或由老师结束本轮"
            else:
                self.feedback = GRIP_PROMPT if self.prompt_at is not None else RAISE_PROMPT
