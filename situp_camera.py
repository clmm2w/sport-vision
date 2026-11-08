"""Prepare and lock one athlete before counting a live camera attempt."""

from math import ceil

from gym_tracking import MAX_SAMPLE_GAP, TargetTracker
from situp_counter import CountResult
from situp_session import SessionResult, SitUpSession


class CameraAttempt:
    """Apply mat identity checks to a timed session without recording students."""

    def __init__(self, hip_zone, motion_zone, prep_seconds=5, test_seconds=60,
                 ready_wait_seconds=20):
        if prep_seconds < 0 or test_seconds <= 0 or ready_wait_seconds <= 0:
            raise ValueError("Preparation must be non-negative; test and ready wait must be positive.")
        self.tracker = TargetTracker(hip_zone, motion_zone)
        self._prep_seconds = prep_seconds
        self._test_seconds = test_seconds
        self._ready_wait_seconds = ready_wait_seconds
        self.session = SitUpSession(prep_seconds=0, test_seconds=test_seconds)
        self._requested_at = None
        self._prep_until = None
        self._started_at = None
        self._last_capture = None
        self._latest_now = None
        self._finished_state = None
        self._pending_reviews = []
        self.landmarks = None
        self.feedback = ""

    @property
    def deadline(self):
        return None if self._started_at is None else self._started_at + self._test_seconds

    def start(self, now):
        if self.snapshot(now).phase in ("prep", "waiting", "running"):
            return False
        self.tracker.reset()
        self.session = SitUpSession(prep_seconds=0, test_seconds=self._test_seconds)
        self._requested_at = now
        self._prep_until = now + self._prep_seconds
        self._started_at = None
        self._last_capture = None
        self._latest_now = now
        self._finished_state = None
        self._pending_reviews = []
        self.landmarks = None
        self.feedback = "Lie down inside the test area"
        return True

    def snapshot(self, now, *, finalize=False):
        self._latest_now = now
        if self._finished_state is not None:
            return self._finished_state
        if self._started_at is not None:
            state = self.session.snapshot(now, finalize=finalize)
            if state.phase == "finished":
                self._finished_state = state
            return state
        empty = CountResult(0, "Waiting for athlete")
        if self._prep_until is None:
            return SessionResult("idle", self._test_seconds, empty)
        if now >= self._prep_until + self._ready_wait_seconds:
            self.feedback = "Ready check timed out. Press Space to try again."
            self.finish("not_ready", now)
            return self._finished_state
        if now < self._prep_until:
            return SessionResult("prep", ceil(self._prep_until - now), empty,
                                 tuple(self._pending_reviews))
        return SessionResult("waiting", 0, empty, tuple(self._pending_reviews))

    def review(self, reason):
        if not reason or self._finished_state is not None:
            return
        if self._started_at is not None:
            self.session.review(reason)
        elif reason not in self._pending_reviews:
            self._pending_reviews.append(reason)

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
                "finished", 0, CountResult(0, "Waiting for athlete"),
                tuple(self._pending_reviews), reason, 0.0, False,
            )

    def update(self, poses, captured_at, now):
        state = self.snapshot(now, finalize=False)
        if state.phase in ("idle", "finished"):
            return state
        if captured_at < self._requested_at or (
                self._last_capture is not None and captured_at <= self._last_capture):
            return state
        self._last_capture = captured_at
        if self._started_at is not None:
            if captured_at < self._started_at:
                return state
            if captured_at >= self._started_at + self._test_seconds:
                # End before tracker.observe: a post-deadline person or long
                # sampling gap cannot invalidate the already completed test.
                state = self.session.update(None, captured_at)
                self._finished_state = state
                return state

        target = self.tracker.observe(poses, captured_at)
        self.landmarks = target.landmarks
        self.feedback = target.reason
        if self._started_at is None:
            if (now >= self._prep_until and 0 <= now - captured_at <= MAX_SAMPLE_GAP
                    and target.ready and target.landmarks and self.tracker.lock()):
                self.session.start_ready(now, target.landmarks)
                self._started_at = now
                for reason in self._pending_reviews:
                    self.session.review(reason)
                self._pending_reviews = []
            return self.snapshot(now, finalize=False)

        if target.retake:
            self.review(target.reason)
            self.finish("retake_required", now)
            return self._finished_state
        state = self.session.update(target.landmarks, captured_at)
        if target.landmarks is None:
            self.review(target.reason or "Tracking interrupted")
        self.feedback = target.reason or state.result.phase
        return self.snapshot(now, finalize=False)
