"""Prepare and lock one athlete before counting a live camera attempt."""

from math import ceil
from math import isfinite

from sport_vision.exercises.tracking import MAX_SAMPLE_GAP, TargetTracker
from sport_vision.exercises.situp_counter import CountResult
from sport_vision.exercises.situp_session import SessionResult, SitUpSession


class CameraAttempt:
    """Apply mat identity checks to a timed session without recording students."""

    def __init__(
        self,
        hip_zone=None,
        motion_zone=None,
        prep_seconds=5,
        test_seconds=60,
        ready_wait_seconds=20,
        *,
        review_mode=False,
        basic_mode=False,
    ):
        if prep_seconds < 0 or test_seconds <= 0 or ready_wait_seconds <= 0:
            raise ValueError("准备时间不能为负数，测试时间和就位等待时间必须为正数。")
        self.review_mode = review_mode
        self.basic_mode = basic_mode
        self._counter_options = {}
        if basic_mode:
            from sport_vision.exercises.situp_basic import BasicMotionCounter, FullFrameTracker

            self._counter_options = {"counter_factory": BasicMotionCounter}
            self.tracker = FullFrameTracker()
        elif review_mode:
            from sport_vision.exercises.situp_review import ReviewMotionCounter

            self._counter_options = {"counter_factory": ReviewMotionCounter}
            self.tracker = TargetTracker(hip_zone, motion_zone, form=ReviewMotionCounter())
        else:
            self.tracker = TargetTracker(hip_zone, motion_zone)
        self._prep_seconds = prep_seconds
        self._test_seconds = test_seconds
        self._ready_wait_seconds = ready_wait_seconds
        self.session = SitUpSession(
            prep_seconds=0, test_seconds=test_seconds, **self._counter_options
        )
        self._requested_at = None
        self._prep_until = None
        self._started_at = None
        self._last_capture = None
        self._latest_now = None
        self._finished_state = None
        self._pending_reviews = []
        self.landmarks = None
        self.feedback = ""
        self.start_allowed = True
        self.ready = False
        self.readiness_at = None
        self._awaiting_lock = False
        self.scheduled_ready = False
        self.scheduled_readiness_at = None
        self._require_prestart_ready = False

    @property
    def deadline(self):
        return None if self._started_at is None else self._started_at + self._test_seconds

    def start(self, now):
        if self.snapshot(now).phase in ("prep", "waiting", "running"):
            return False
        self.tracker.reset()
        self.session = SitUpSession(
            prep_seconds=0, test_seconds=self._test_seconds, **self._counter_options
        )
        self._requested_at = now
        self._prep_until = now + self._prep_seconds
        self._started_at = None
        self._last_capture = None
        self._latest_now = now
        self._finished_state = None
        self._pending_reviews = []
        self.landmarks = None
        self.ready = False
        self.readiness_at = None
        self._awaiting_lock = False
        self.scheduled_ready = False
        self.scheduled_readiness_at = None
        self._require_prestart_ready = False
        self.feedback = (
            "请在垫上做好准备，让肩、髋、膝清晰入镜" if self.basic_mode else "请在测试区内躺稳"
        )
        return True

    def start_synchronised(
        self, start_at: float, now: float, *, require_ready: bool = True
    ) -> None:
        """四路屏障通过后预置共同起点；起点前的画面不能参与计数。"""
        if (
            not isfinite(start_at)
            or start_at <= now
            or self._started_at is not None
            or self._prep_until is None
            or start_at < self._prep_until
            or self._finished_state is not None
        ):
            raise ValueError("当前轮次无法设置同步开始时间。")
        ready = (
            self.ready
            and self.landmarks is not None
            and self.readiness_at is not None
            and 0 <= now - self.readiness_at <= 0.75
        )
        if require_ready and not ready:
            raise ValueError("运动员尚未稳定就位，无法同步开始。")
        if not require_ready and not self.basic_mode:
            raise ValueError("口令开测只用于基本计数模式。")
        locked = ready and self.tracker.lock()
        if require_ready and not locked:
            raise ValueError("运动员尚未稳定就位，无法同步开始。")
        if locked:
            self.session.start_ready(start_at, self.landmarks)
        else:
            self.session.start(start_at)
        self._awaiting_lock = not locked
        self._require_prestart_ready = require_ready
        self.scheduled_ready = ready
        self.scheduled_readiness_at = self.readiness_at
        self._started_at = start_at
        for reason in self._pending_reviews:
            self.session.review(reason)
        self._pending_reviews = []

    def snapshot(self, now, *, finalize=False):
        self._latest_now = now
        if self._finished_state is not None:
            return self._finished_state
        if self._started_at is not None:
            state = self.session.snapshot(now, finalize=finalize)
            if state.phase == "finished":
                self._finished_state = state
            return state
        empty = CountResult(0, "正在等待运动员就位")
        if self._prep_until is None:
            return SessionResult("idle", self._test_seconds, empty)
        if not self.basic_mode and now >= self._prep_until + self._ready_wait_seconds:
            self.feedback = f"就位检查超时，上次提示：{self.feedback}。请按空格键重试。"
            self.finish("not_ready", now)
            return self._finished_state
        if now < self._prep_until:
            return SessionResult(
                "prep", ceil(self._prep_until - now), empty, tuple(self._pending_reviews)
            )
        return SessionResult("waiting", 0, empty, tuple(self._pending_reviews))

    def review(self, reason):
        if not reason or self._finished_state is not None:
            return
        if self._started_at is not None:
            self.session.review(reason)
        elif reason not in self._pending_reviews:
            self._pending_reviews.append(reason)

    def advance_preparation(self, now):
        """用最近确认的就位状态开测，不额外等待下一次模型推理。"""
        if (
            self._started_at is not None
            or self._finished_state is not None
            or self._prep_until is None
            or not self.start_allowed
            or now < self._prep_until
            or not self.ready
            or self.landmarks is None
            or self.readiness_at is None
            or not 0 <= now - self.readiness_at <= (0.75 if self.basic_mode else MAX_SAMPLE_GAP)
            or not self.tracker.lock()
        ):
            return False
        self.session.start_ready(now, self.landmarks)
        if self.review_mode:
            self.session.review("复核试测：未核验手位和肘部触膝")
        self._started_at = now
        for reason in self._pending_reviews:
            self.session.review(reason)
        self._pending_reviews = []
        return True

    def finish(self, reason="early_stop", now=None):
        if self._finished_state is not None or self._requested_at is None:
            return
        if now is None:
            now = self._latest_now
        if self._started_at is not None:
            self.session.finish(reason, now)
            self._finished_state = self.session.snapshot(now, finalize=False)
        else:
            self._finished_state = SessionResult(
                "finished",
                0,
                CountResult(0, "正在等待运动员就位"),
                tuple(self._pending_reviews),
                reason,
                0.0,
                False,
            )

    def update(self, poses, captured_at, now):
        state = self.snapshot(now, finalize=False)
        if state.phase in ("idle", "finished"):
            return state
        if captured_at < self._requested_at or (
            self._last_capture is not None and captured_at <= self._last_capture
        ):
            return state
        self._last_capture = captured_at
        if self._started_at is not None:
            if self._require_prestart_ready and captured_at <= self._started_at:
                # 同步起点前仍检查原运动员，不把预备动作送入计数器。
                target = self.tracker.observe(poses, captured_at)
                self.landmarks = target.landmarks
                self.ready = bool(
                    target.landmarks is not None and self.tracker._form.can_start(target.landmarks)
                )
                self.readiness_at = captured_at
                self.scheduled_ready = self.ready
                self.scheduled_readiness_at = captured_at
                if self.ready:
                    self.session.refresh_prestart_reference(target.landmarks, captured_at)
                self.feedback = target.reason or (
                    "已就位，请等待开始口令" if self.ready else "运动员尚未就位，请恢复准备姿势"
                )
                return self.snapshot(now, finalize=False)
            if captured_at < self._started_at:
                return state
            if captured_at >= self._started_at + self._test_seconds:
                # End before tracker.observe: a post-deadline person or long
                # sampling gap cannot invalidate the already completed test.
                state = self.session.update(None, captured_at)
                self._finished_state = state
                return state

        if self.basic_mode:
            target = self.tracker.observe(poses, captured_at, wait_for_low=not self._awaiting_lock)
        else:
            target = self.tracker.observe(poses, captured_at)
        self.landmarks = target.landmarks
        self.ready = bool(target.ready and target.landmarks)
        self.readiness_at = captured_at
        self.feedback = target.reason
        if self._started_at is not None and self._awaiting_lock:
            if target.ready and self.tracker.lock():
                self._awaiting_lock = False
            else:
                self.session.update(None, captured_at)
                self.review(target.reason or "开测后尚未稳定识别运动员")
                return self.snapshot(now, finalize=False)
        if self._started_at is None:
            self.advance_preparation(now)
            return self.snapshot(now, finalize=False)

        if target.retake:
            self.review(target.reason)
            self.finish("retake_required", now)
            return self._finished_state
        old_low = self.session.low_anchor if self.basic_mode else None
        state = self.session.update(
            target.landmarks, captured_at, identity_uncertain=target.identity_uncertain
        )
        if self.basic_mode:
            low = self.session.low_anchor
            if low is not None and low is not old_low:
                self.tracker.confirm_low(low)
        if target.landmarks is None or target.identity_uncertain:
            self.review(target.reason or "跟踪中断")
        self.feedback = target.reason or state.result.phase
        return self.snapshot(now, finalize=False)
