"""Deterministic lifecycle, image geometry, identity and speech regression tests."""

from dataclasses import replace
from pathlib import Path
from io import StringIO
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from sport_vision.cli.pullup_demo import PullUpSpeech, parse_args, run
from sport_vision.exercises.pullup_session import Observation, PullUpConfig, PullUpSession
from sport_vision.vision.pullup_vision import BarLine, CameraMotion, PullUpVision
from sport_vision.exercises.situp_counter import Landmark


READY = Observation(present=True, occupied=True, valid=True, hanging=True, bottom=True)
TOP = replace(READY, hanging=False, bottom=False, top=True)
WAIT = Observation(present=True, occupied=True)
RAISED = replace(WAIT, raised=True)


def pose(shift=0, lift=0, grip=False, hands=0):
    p = [Landmark(0, 0, 0)] * 33
    xy = {
        0: (200, 180),
        11: (150, 220),
        12: (250, 220),
        13: (140, 290),
        14: (260, 290),
        15: (130, 360),
        16: (270, 360),
        23: (160, 380),
        24: (240, 380),
        25: (160, 470),
        26: (240, 470),
        27: (160, 560),
        28: (240, 560),
        29: (155, 560),
        30: (245, 560),
        31: (170, 565),
        32: (230, 565),
    }
    if hands or grip:
        xy.update({13: (140, 160), 15: (130, 100)})
    if hands == 2 or grip:
        xy.update({14: (260, 160), 16: (270, 100)})
    for i, (x, y) in xy.items():
        p[i] = Landmark(x + shift, y - lift if i not in (15, 16) or not grip else y, 1)
    return p


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.s = PullUpSession()
        self.time = -0.1

    def feed(self, ob, seconds, *, speech_pending=False):
        for _ in range(round(seconds * 10)):
            self.time = round(self.time + 0.1, 6)
            self.s.update(ob, self.time)
            self.s.advance_preparation(self.time, speech_pending=speech_pending)

    def start(self):
        self.feed(RAISED, 0.6)
        self.feed(READY, 0.9)
        self.assertEqual(self.s.phase, "confirming")
        self.assertEqual(
            self.s.drain_events(),
            [("prompt", "请双手正握横杠，伸直双臂悬垂"), ("prepare", "预备")],
        )
        self.feed(READY, 0.5)
        self.assertEqual(self.s.phase, "running")
        self.assertEqual(self.s.drain_events(), [("start", "开始")])

    def test_single_prompt_and_no_prestart_count(self):
        self.feed(RAISED, 2)
        self.assertEqual(self.s.drain_events(), [("prompt", "请双手正握横杠，伸直双臂悬垂")])
        self.feed(TOP, 1)
        self.assertEqual(self.s.count, 0)
        self.assertNotEqual(self.s.phase, "running")

    def test_brief_wave_does_not_prompt(self):
        self.feed(RAISED, 0.4)
        self.feed(WAIT, 0.2)
        self.feed(RAISED, 0.4)
        self.assertEqual(self.s.drain_events(), [])

    def test_standing_straight_arms_cannot_start(self):
        self.feed(replace(READY, hanging=False, raised=True), 2)
        self.assertNotEqual(self.s.phase, "running")

    def test_direct_hang_cannot_start_without_raise(self):
        self.feed(READY, 3)
        self.assertEqual(self.s.phase, "waiting")
        self.assertEqual(self.s.drain_events(), [])

    def test_preparation_cancelled_on_early_pull_and_restarted_after_hang(self):
        self.feed(RAISED, 0.6)
        self.feed(READY, 0.9)
        self.s.drain_events()
        self.feed(replace(TOP, hanging=True), 0.2)
        self.assertEqual(self.s.drain_events(), [("cancel_prepare", "")])
        self.assertEqual(self.s.count, 0)
        self.assertEqual(self.s.phase, "awaiting_bar")
        self.feed(READY, 1.4)
        self.assertEqual(self.s.drain_events(), [("prepare", "预备"), ("start", "开始")])

    def test_hang_without_scoring_bottom_starts_but_requires_bottom_to_count(self):
        self.feed(RAISED, 0.6)
        self.feed(replace(READY, valid=False, bottom=False), 1.4)
        self.assertEqual(self.s.phase, "running")
        self.assertFalse(self.s.counter.armed)
        self.feed(TOP, 0.3)
        self.assertEqual(self.s.count, 0)
        self.feed(READY, 0.3)
        self.feed(TOP, 0.2)
        self.assertEqual(self.s.count, 1)

    def test_initial_bottom_needs_full_hold_within_current_preparation(self):
        self.feed(RAISED, 0.6)
        self.feed(READY, 0.9)
        self.feed(replace(READY, released=True), 0.1)
        self.feed(READY, 0.2)
        self.feed(replace(READY, bottom=False), 1.2)
        self.assertEqual(self.s.phase, "running")
        self.assertFalse(self.s.counter.armed)

    def test_initial_bottom_is_retained_through_angle_jitter_when_scoring_is_valid(self):
        self.feed(RAISED, 0.6)
        self.feed(READY, 0.3)
        self.feed(replace(READY, bottom=False), 1.1)
        self.assertEqual(self.s.phase, "running")
        self.assertTrue(self.s.counter.armed)

    def test_invalid_scoring_frame_clears_initial_bottom_without_canceling_start(self):
        self.feed(RAISED, 0.6)
        self.feed(READY, 0.9)
        self.feed(replace(READY, valid=False), 0.1)
        self.feed(replace(READY, bottom=False), 0.4)
        self.assertEqual(self.s.phase, "running")
        self.assertFalse(self.s.counter.armed)

    def test_preparation_cannot_start_on_stale_frame_or_new_target(self):
        self.feed(replace(RAISED, target_id=1), 0.6)
        self.feed(replace(READY, target_id=2), 2)
        self.assertEqual([kind for kind, _ in self.s.drain_events()], ["prompt"])
        self.feed(replace(READY, target_id=1), 0.9)
        self.assertFalse(self.s.advance_preparation(self.time + 0.5))
        self.assertFalse(self.s.advance_preparation(self.time + 1))
        self.assertEqual([kind for kind, _ in self.s.drain_events()], ["prepare", "cancel_prepare"])
        self.assertIsNone(self.s.started_at)

    def test_prepare_waits_at_most_one_second_for_speech_and_ignores_prestart_frames(self):
        self.feed(RAISED, 0.6)
        self.feed(READY, 1.8, speech_pending=True)
        self.assertEqual(self.s.phase, "confirming")
        self.assertTrue(self.s.advance_preparation(self.time + 0.1, speech_pending=True))
        self.s.update(TOP, self.time + 0.05)
        self.time += 0.1
        self.feed(TOP, 0.1)
        self.assertEqual(self.s.count, 0)
        self.feed(TOP, 0.1)
        self.assertEqual(self.s.count, 1)

    def test_timeout_requires_lowering_then_new_raise(self):
        self.feed(replace(RAISED, target_id=1), 33)
        self.assertEqual(len(self.s.drain_events()), 1)
        self.feed(replace(RAISED, target_id=2), 2)
        self.assertEqual(self.s.drain_events(), [])
        self.feed(replace(WAIT, target_id=2), 0.1)
        self.feed(replace(RAISED, target_id=2), 0.6)
        self.assertEqual(len(self.s.drain_events()), 1)

    def test_complete_reps_top_hold_half_and_incomplete_extension(self):
        self.start()
        self.feed(replace(TOP, top=False), 0.5)
        self.assertEqual(self.s.count, 0)
        self.feed(TOP, 1)
        self.assertEqual(self.s.count, 1)
        self.feed(replace(TOP, top=False), 0.3)
        self.feed(TOP, 0.3)
        self.assertEqual(self.s.count, 1)
        self.feed(READY, 0.3)
        self.feed(TOP, 0.2)
        self.assertEqual(self.s.count, 2)

    def test_threshold_jitter_cannot_accumulate(self):
        self.start()
        for _ in range(5):
            self.feed(TOP, 0.1)
            self.feed(replace(TOP, top=False), 0.1)
        self.assertEqual(self.s.count, 0)

    def test_occlusion_requires_new_bottom(self):
        self.start()
        self.feed(Observation(issue="Face obscured"), 0.1)
        self.feed(TOP, 0.3)
        self.assertEqual(self.s.count, 0)
        self.assertIn("Face obscured", self.s.reviews)
        self.feed(READY, 0.3)
        self.feed(TOP, 0.2)
        self.assertEqual(self.s.count, 1)

    def test_time_gap_resets_pending_top(self):
        self.start()
        self.feed(TOP, 0.1)
        self.time += 1
        self.s.update(TOP, self.time)
        self.feed(TOP, 0.2)
        self.assertEqual(self.s.count, 0)
        self.assertIn("画面间隔过长", self.s.reviews)

    def test_bad_timestamps_rejected(self):
        self.s.update(WAIT, 1)
        for now in (1, 0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                self.s.update(WAIT, now)

    def test_occlusion_and_single_hand_never_end(self):
        self.start()
        self.feed(Observation(issue="Missing wrists", unobservable=True), 2)
        self.feed(replace(WAIT, issue="Single hand released"), 2)
        self.assertEqual(self.s.phase, "running")

    def test_persistent_occlusion_keeps_clock_for_review(self):
        self.start()
        self.feed(Observation(issue="Missing wrists", unobservable=True), 3.1)
        self.assertEqual(self.s.phase, "running")
        self.assertEqual(self.s.reason, "")
        self.assertAlmostEqual(self.s.elapsed(self.time), 3.1)
        self.assertIn("Missing wrists", self.s.reviews)
        self.assertEqual(self.s.drain_events(), [])

    def test_sustained_slow_feed_keeps_clock_for_review(self):
        self.start()
        for _ in range(12):
            self.time += 0.3
            self.s.update(TOP, self.time)
        self.assertEqual(self.s.phase, "running")
        self.assertEqual(self.s.reason, "")
        self.assertAlmostEqual(self.s.elapsed(self.time), 3.6)
        self.assertEqual(self.s.count, 0)
        self.assertIn("画面间隔过长", self.s.reviews)

    def test_release_zero_score_and_frozen_result(self):
        self.start()
        self.feed(replace(WAIT, released=True), 0.9)
        self.assertEqual(self.s.phase, "finished")
        self.assertEqual(self.s.drain_events(), [("finish", "测试结束，本次完成0个引体向上。")])
        elapsed = self.s.elapsed(self.time)
        self.feed(TOP, 1)
        self.s.finish(self.time)
        self.assertEqual(self.s.count, 0)
        self.assertEqual(self.s.elapsed(self.time), elapsed)
        self.assertEqual(self.s.drain_events(), [])

    def test_release_gap_cannot_finish(self):
        self.start()
        self.feed(replace(WAIT, released=True), 0.5)
        self.time += 1
        self.s.update(replace(WAIT, released=True), self.time)
        self.assertEqual(self.s.phase, "running")

    def test_manual_end_preserves_score(self):
        self.start()
        self.feed(TOP, 0.2)
        self.s.finish(self.time, "manual")
        self.assertEqual(self.s.count, 1)
        self.assertIn("已确认1个", self.s.drain_events()[-1][1])

    def test_fatal_tracking_error_preserves_score_and_requires_review(self):
        self.start()
        self.feed(TOP, 0.2)
        self.s.drain_events()
        self.feed(Observation(fatal=True, occupied=True, issue="测试区内出现多人"), 0.1)
        self.feed(READY, 1)
        self.feed(TOP, 1)
        self.assertEqual(self.s.phase, "running")
        self.assertEqual(self.s.reason, "")
        self.assertEqual(self.s.count, 1)
        self.assertIn("测试区内出现多人", self.s.reviews)
        self.assertGreater(self.s.elapsed(self.time), 2)
        self.assertEqual(self.s.drain_events(), [])
        self.s.finish(self.time, "manual")
        elapsed = self.s.elapsed(self.time)
        self.feed(TOP, 1)
        self.assertEqual(self.s.elapsed(self.time), elapsed)
        self.assertIn("请老师复核", self.s.drain_events()[0][1])

    def test_disconnect_and_truncated_video_need_review(self):
        for reason in ("equipment_interrupted", "video_truncated"):
            s = PullUpSession()
            s.finish(0, reason)
            self.assertEqual(s.reviews, [reason])
            events = s.drain_events()
            self.assertEqual(len(events), 1)
            self.assertTrue(events[0][1].startswith("测试未开始，未生成成绩。请老师复核。"))
            self.assertIn(
                "设备中断" if reason == "equipment_interrupted" else "录像提前结束", events[0][1]
            )

    def test_result_requires_minimum_time_and_empty_area(self):
        self.start()
        self.s.finish(self.time)
        self.s.drain_events()
        self.feed(WAIT, 5.2)
        self.assertEqual(self.s.phase, "finished")
        self.feed(Observation(), 2.1)
        self.assertEqual(self.s.phase, "waiting")
        self.assertEqual(self.s.count, 0)

    def test_video_does_not_reset(self):
        self.s.finish(0)
        for n in range(101):
            self.s.update(Observation(), n / 10, auto_reset=False)
        self.assertEqual(self.s.phase, "finished")

    def test_departure_before_start_releases_attempt(self):
        self.feed(RAISED, 0.6)
        self.s.drain_events()
        generation = self.s.generation
        self.feed(Observation(), 2.1)
        self.assertGreater(self.s.generation, generation)
        self.assertIsNone(self.s.prompt_at)

    def test_ready_confirmation_cannot_bridge_missing_frame(self):
        self.feed(RAISED, 0.6)
        self.feed(READY, 0.6)
        self.feed(Observation(occupied=True), 0.1)
        self.feed(READY, 0.6)
        self.assertNotEqual(self.s.phase, "running")


class VisionTests(unittest.TestCase):
    def setUp(self):
        self.cfg = PullUpConfig()
        self.line = BarLine(50, 100, 350, 100)
        self.frame = np.zeros((640, 400, 3), np.uint8)
        self.v = PullUpVision.__new__(PullUpVision)
        self.v.config = self.cfg
        self.v.pose_detector = None
        self.v.reset()
        self.v.set_bar(self.line, self.frame)

    def observe(self, p, now, running=False, chin=(200, 200), frame=None):
        with (
            patch("sport_vision.vision.pullup_vision.detect_poses", return_value=p),
            patch.object(self.v, "_face", return_value=chin),
        ):
            return self.v.observe(
                self.frame if frame is None else frame, round(now * 1000), now, running=running
            )

    def calibrate(self, frame=None):
        for n in range(6):
            self.observe([pose()], n / 10, frame=frame)
        for n in range(6, 16):
            ob = self.observe([pose(grip=True, lift=30)], n / 10, frame=frame)
        self.assertTrue(ob.hanging)
        self.assertTrue(ob.valid)

    def test_bar_validation_normalizes_and_rejects_invalid_marks(self):
        self.assertEqual(BarLine(350, 105, 50, 95).validate(self.frame), BarLine(50, 95, 350, 105))
        invalid = (
            BarLine(50, 100, 70, 100),
            BarLine(50, 100, 50, 200),
            BarLine(-1, 100, 350, 100),
            BarLine(50, 100, 400, 100),
            BarLine(50, 100, 350, 200),
            BarLine(50, float("nan"), 350, 100),
            BarLine(50, 100, float("inf"), 100),
        )
        for line in invalid:
            with self.subTest(line=line), self.assertRaises(ValueError):
                self.v.set_bar(line, self.frame)
        self.assertEqual(self.v.bar.line, self.line)

    def test_unmarked_bar_cannot_prompt_or_start(self):
        self.v = PullUpVision.__new__(PullUpVision)
        self.v.config = self.cfg
        self.v.pose_detector = None
        self.v.reset()
        session = PullUpSession(self.cfg)
        for n in range(20):
            ob = self.observe([pose() if n < 6 else pose(grip=True, lift=30)], n / 10)
            session.update(ob, n / 10)
            self.assertFalse(ob.valid)
            self.assertFalse(ob.raised)
            self.assertIn("标记横杠", ob.issue)
        self.assertEqual(session.phase, "waiting")
        self.assertEqual(session.drain_events(), [])

    def test_manual_bar_counts_on_image_with_no_edges(self):
        session = PullUpSession(self.cfg)
        for n in range(27):
            if n < 6:
                athlete = pose()
            elif n < 12:
                athlete = pose(hands=1)
            else:
                athlete = pose(grip=True, lift=30)
            session.update(self.observe([athlete], n / 10), n / 10)
            session.advance_preparation(n / 10)
        self.assertEqual(session.phase, "running")
        for n in range(27, 30):
            ob = self.observe([pose(grip=True, lift=70)], n / 10, True, chin=(200, 90))
            session.update(ob, n / 10)
        self.assertEqual(session.count, 1)
        self.assertEqual(self.v.bar.line, self.line)

    def test_walk_into_position_locks_region_only_after_gripping(self):
        self.v.set_bar(BarLine(150, 100, 390, 100), self.frame)
        for n in range(6):
            ob = self.observe([pose(shift=-120)], n / 10)
            self.assertFalse(ob.fatal)
            self.assertIsNone(self.v.region)
        self.assertIsNotNone(self.v.support)
        # A 200-pixel move exceeds the identity threshold, but the athlete has not gripped yet.
        ob = self.observe([pose(shift=80)], 0.6)
        self.assertFalse(ob.fatal)
        self.assertIsNone(self.v.region)
        self.assertIsNone(self.v.support)
        for n in range(7, 11):
            self.observe([pose(shift=80)], n / 10)
        ob = self.observe([pose(shift=80, grip=True, lift=30)], 1.1, chin=(280, 200))
        self.assertFalse(ob.fatal)
        self.assertTrue(ob.hanging)
        self.assertIsNotNone(self.v.region)
        # Once the station is locked, the same jump must still fail identity continuity.
        self.assertTrue(self.observe([pose(shift=-120)], 1.2).fatal)

    def test_reset_retains_fixed_bar_and_camera_reference(self):
        self.calibrate()
        reference = self.v.camera_motion.reference
        motion = self.v.camera_motion
        self.v.reset()
        self.assertEqual(self.v.bar.line, self.line)
        self.assertEqual(self.v.bar.frame_shape, (640, 400))
        self.assertIs(self.v.camera_motion, motion)
        self.assertIs(self.v.camera_motion.reference, reference)
        self.assertIsNone(self.v.support)
        self.assertIsNone(self.v.anchor)
        self.calibrate()
        self.assertTrue(
            self.observe([pose(grip=True, lift=70, shift=10)], 1.6, True, chin=(210, 90)).top
        )
        self.assertEqual(self.v.bar.line, self.line)

    def test_resolution_change_invalidates_until_remarked(self):
        self.calibrate()
        different_size = np.zeros((480, 400, 3), np.uint8)
        ob = self.observe([], 1.6, True, frame=different_size)
        self.assertTrue(ob.fatal)
        self.assertIn("画面尺寸已改变", ob.issue)
        self.v.reset()
        ob = self.observe([pose(grip=True, lift=30)], 2, frame=self.frame)
        self.assertTrue(ob.fatal)
        self.v.set_bar(self.line, self.frame)
        self.assertFalse(self.v.bar.failed)
        self.calibrate()

    def test_camera_motion_invalidates_until_remarked(self):
        rng = np.random.default_rng(14)
        reference = rng.integers(0, 256, self.frame.shape, dtype=np.uint8)
        translated = cv2.warpAffine(reference, np.float32([[1, 0, 20], [0, 1, 0]]), (400, 640))
        self.v.set_bar(self.line, reference)
        # Reset before the first frame must still compare with the teacher's image.
        self.v.reset()
        ob = self.observe([pose()], 0, frame=translated)
        self.assertTrue(ob.fatal)
        self.assertIn("摄像头发生移动", ob.issue)
        self.v.reset()
        self.assertTrue(self.observe([pose()], 0.1, frame=reference).fatal)
        self.v.set_bar(self.line, translated)
        self.assertFalse(self.v.bar.failed)
        self.calibrate(frame=translated)

    def test_visible_palms_prevent_false_release(self):
        self.calibrate()
        athlete = pose(grip=True, lift=70)
        for wrist, pinky, index in ((15, 17, 19), (16, 18, 20)):
            x = athlete[wrist].x
            athlete[wrist] = Landmark(x, 130, 1)
            athlete[pinky] = Landmark(x - 3, 100, 1)
            athlete[index] = Landmark(x + 3, 100, 1)
        observation = self.observe([athlete], 1.6, True, chin=(200, 90))
        self.assertTrue(observation.top)
        self.assertFalse(observation.released)

    def test_single_and_both_raised_hands(self):
        for hands in (1, 2):
            self.v.reset()
            for n in range(5):
                self.observe([pose()], n / 10)
            ob = self.observe([pose(hands=hands)], 0.5)
            self.assertTrue(ob.raised)
            self.assertFalse(ob.hanging)

    def test_standing_grip_without_lift_never_hanging(self):
        for n in range(10):
            ob = self.observe([pose(grip=True)], n / 10)
        self.assertFalse(ob.hanging)

    def test_observed_body_and_feet_lift_confirms_hang(self):
        self.calibrate()
        ob = self.observe([pose(grip=True, lift=30)], 1.6)
        self.assertTrue(ob.hanging)
        self.assertTrue(ob.bottom)
        self.assertFalse(ob.top)
        ob = self.observe([pose(grip=True)], 1.7)
        self.assertFalse(ob.hanging)

    def test_chin_clearance_and_foot_support_gate_actual_top(self):
        self.calibrate()
        athlete = pose(grip=True, lift=70)
        self.assertFalse(self.observe([athlete], 1.6, True, chin=(200, 99)).top)
        self.assertTrue(self.observe([athlete], 1.7, True, chin=(200, 90)).top)
        standing = pose()
        for frame, violation in enumerate(("support", "occlusion", "swing"), start=18):
            with self.subTest(violation=violation):
                altered = athlete.copy()
                for i in (27, 28, 29, 30, 31, 32):
                    p = athlete[i]
                    if violation == "support":
                        altered[i] = standing[i]
                    elif violation == "occlusion":
                        altered[i] = Landmark(p.x, p.y, 0)
                    else:
                        altered[i] = Landmark(p.x + 90, p.y, 1)
                ob = self.observe([altered], frame / 10, True, chin=(200, 90))
                self.assertFalse(ob.valid)
                self.assertFalse(ob.top)
                self.assertTrue(ob.issue)

    def test_two_people_and_identity_jump_are_not_scored(self):
        self.observe([pose()], 0)
        ob = self.observe([pose(), pose(shift=100)], 0.1, True)
        self.assertFalse(ob.valid)
        self.assertTrue(ob.fatal)
        ob = self.observe([pose(shift=200)], 0.2, True)
        self.assertIn("身份", ob.issue)
        self.assertFalse(ob.valid)

    def test_marked_bar_ignores_bystanders_outside_lane(self):
        self.calibrate()
        ob = self.observe([pose(shift=300), pose(grip=True, lift=70)], 1.6, True, chin=(200, 90))
        self.assertTrue(ob.top)
        partial = [Landmark(0, 0, 0)] * 33
        partial[15] = Landmark(275, 180, 1)
        ob = self.observe([partial, pose(grip=True, lift=70)], 1.7, True, chin=(200, 90))
        self.assertTrue(ob.occupied)
        self.assertTrue(ob.fatal)
        self.assertFalse(ob.top)

    def test_long_loss_and_bar_failure_require_review(self):
        self.calibrate()
        self.assertFalse(self.observe([], 1.6, True).fatal)
        self.assertTrue(self.observe([], 2.6, True).fatal)
        self.v.reset()
        self.calibrate()
        self.v.bar.invalidate("Bar calibration invalid")
        ob = self.observe([pose(grip=True, lift=30)], 1.6, True)
        self.assertTrue(ob.fatal)
        self.assertFalse(ob.released)

    def test_missing_wrists_cannot_release(self):
        for n in range(6):
            self.observe([pose(grip=True)], n / 10)
        p = pose()
        p[15] = Landmark(100, 400, 0)
        ob = self.observe([p], 0.6, True)
        self.assertFalse(ob.released)

    def test_both_wrists_release_but_one_does_not(self):
        for n in range(6):
            self.observe([pose(grip=True)], n / 10)
        self.assertFalse(self.observe([pose(hands=1)], 0.6, True).released)
        self.assertTrue(self.observe([pose()], 0.7, True).released)

    def test_background_camera_translation_detected(self):
        rng = np.random.default_rng(14)
        frame = rng.integers(0, 256, (640, 640, 3), dtype=np.uint8)
        motion = CameraMotion()
        self.assertFalse(motion.moved(frame, pose(), 100))
        self.assertFalse(motion.moved(frame, pose(), 100))
        translated = cv2.warpAffine(frame, np.float32([[1, 0, 20], [0, 1, 0]]), (640, 640))
        self.assertTrue(motion.moved(translated, pose(), 100))

    def test_high_resolution_motion_keeps_threshold_in_original_pixels(self):
        rng = np.random.default_rng(37)
        gray = rng.integers(0, 256, (1080, 1920), dtype=np.uint8)
        frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        motion = CameraMotion()
        self.assertFalse(motion.moved(frame, pose(), 100))
        self.assertEqual(motion.reference.shape, (720, 1280))
        for distance, moved in ((6, False), (18, True)):
            translated = cv2.warpAffine(
                frame, np.float32([[1, 0, distance], [0, 1, 0]]), (1920, 1080)
            )
            self.assertEqual(motion.moved(translated, pose(), 100), moved)

    def test_face_must_match_athlete_and_be_large_enough(self):
        def face(x, width=0.15):
            pts = [SimpleNamespace(x=x, y=180 / 640) for _ in range(478)]
            pts[234] = SimpleNamespace(x=x - width / 2, y=0.3)
            pts[454] = SimpleNamespace(x=x + width / 2, y=0.3)
            pts[152] = SimpleNamespace(x=x, y=0.34)
            return pts

        for faces, expected in (
            ([face(0.5)], True),
            ([face(0.9)], False),
            ([face(0.5, 0.02)], False),
            ([face(0.5), face(0.5)], False),
            ([], False),
        ):
            self.v.face_detector = SimpleNamespace(
                detect_for_video=lambda *args: SimpleNamespace(face_landmarks=faces)
            )
            result = self.v._face(self.frame, pose(), 1, 100)
            self.assertEqual(result is not None, expected)

    def test_gpu_head_crop_keeps_original_pixels_and_face_ambiguity(self):
        self.v._gpu_pose = object()

        def face(width):
            points = [SimpleNamespace(x=0.5, y=0.5)] * 478
            points[234] = SimpleNamespace(x=0.5 - width / 2, y=0.5)
            points[454] = SimpleNamespace(x=0.5 + width / 2, y=0.5)
            points[152] = SimpleNamespace(x=0.5, y=0.4)
            return points

        def detect(image):
            self.assertEqual(image.numpy_view().shape, (300, 300, 3))
            return SimpleNamespace(face_landmarks=faces)

        self.v.face_detector = SimpleNamespace(detect=detect)
        for faces, expected in (
            ([face(0.15)], (200, 150)),
            ([face(0.05)], None),
            ([face(0.15), face(0.15)], None),
        ):
            self.assertEqual(self.v._face(self.frame, pose(), 1, 100), expected)


class SpeechTests(unittest.TestCase):
    def test_start_protected_counts_coalesced_and_final_replaces(self):
        calls = []
        backend = SimpleNamespace(busy=True, play=calls.append)
        speech = PullUpSpeech(backend)
        speech.event("start", "开始测试")
        speech.event("count", "1")
        speech.event("count", "2")
        speech.poll()
        self.assertEqual(calls, ["开始测试"])
        backend.busy = False
        speech.poll()
        self.assertEqual(calls, ["开始测试", "2"])
        speech.event("count", "3")
        speech.event("finish", "测试结束")
        speech.poll()
        speech.event("count", "4")
        speech.poll()
        self.assertEqual(calls, ["开始测试", "2", "测试结束"])


class RunnerTests(unittest.TestCase):
    def test_cli_rejects_invalid_modes_and_overwrite(self):
        with TemporaryDirectory() as directory:
            model = Path(directory) / "model.task"
            model.touch()
            output = Path(directory) / "existing.mp4"
            output.write_bytes(b"keep")
            common = ["--model", str(model), "--face-model", str(model)]
            for invalid in (
                [],
                ["--camera", "--no-preview"],
                ["--camera", "-1"],
                ["--camera", "--output", str(output)],
                [str(output), "--record"],
                [str(output), "--output", str(output)],
            ):
                with (
                    self.subTest(invalid=invalid),
                    patch("sys.stderr", new=StringIO()),
                    self.assertRaises(SystemExit),
                ):
                    parse_args(common + invalid)
            self.assertEqual(output.read_bytes(), b"keep")
            self.assertEqual(parse_args(common + ["--camera"]).camera, 0)

    def test_complete_video_counts_once_and_stops_at_release(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "source.mp4"
            writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 10, (400, 640))
            for _ in range(50):
                writer.write(np.zeros((640, 400, 3), np.uint8))
            writer.release()
            sequence = (
                [RAISED] * 6
                + [READY] * 14
                + [TOP] * 3
                + [replace(WAIT, released=True)] * 9
                + [TOP] * 29
            )

            def observe(*args, **kwargs):
                return sequence.pop(0)

            fake = SimpleNamespace(
                bar=SimpleNamespace(line=None, failed=False),
                chin=None,
                landmarks=None,
                observe=observe,
                set_bar=lambda *args: None,
            )
            args = SimpleNamespace(
                camera=None,
                record=False,
                model=Path("pose"),
                face_model=Path("face"),
                silent=True,
                video=source,
                output=None,
                preview=False,
                bar_line=(50, 100, 350, 100),
            )
            with (
                patch("sport_vision.cli.pullup_demo.PullUpVision") as constructor,
                patch("builtins.print") as printed,
            ):
                constructor.return_value.__enter__.return_value = fake
                run(args)
            logs = "\n".join(str(c) for c in printed.call_args_list)
            self.assertIn("本次完成1个引体向上", logs)
            self.assertEqual(len(sequence), 29)
            self.assertNotIn("video_truncated", logs)

    def test_video_pipeline_exports_and_reports_truncation(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "source.mp4"
            output = Path(directory) / "result.mp4"
            writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 10, (400, 640))
            for _ in range(15):
                writer.write(np.zeros((640, 400, 3), np.uint8))
            writer.release()
            fake = SimpleNamespace(
                bar=SimpleNamespace(line=None, failed=False),
                chin=None,
                landmarks=None,
                observe=lambda *a, **k: READY,
                set_bar=lambda *args: None,
            )
            args = SimpleNamespace(
                camera=None,
                record=False,
                model=Path("pose"),
                face_model=Path("face"),
                silent=True,
                video=source,
                output=output,
                preview=False,
                bar_line=(50, 100, 350, 100),
            )
            with (
                patch("sport_vision.cli.pullup_demo.PullUpVision") as constructor,
                patch("builtins.print") as printed,
            ):
                constructor.return_value.__enter__.return_value = fake
                run(args)
            self.assertTrue(output.is_file())
            capture = cv2.VideoCapture(str(output))
            self.assertEqual(capture.get(cv2.CAP_PROP_FRAME_COUNT), 15)
            capture.release()
            self.assertTrue(any("录像提前结束" in str(c) for c in printed.call_args_list))


if __name__ == "__main__":
    unittest.main()
