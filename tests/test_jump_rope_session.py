"""验证正式单机位跳绳的准备、计时与截止前计分。"""

import unittest

import cv2
import numpy as np

from sport_vision.application.jump_rope_desktop import JumpRopeSession
from sport_vision.exercises.situp_counter import Landmark


class JumpRopeSessionTests(unittest.TestCase):
    def setUp(self):
        self.session = JumpRopeSession()
        self.blank = np.full((300, 320, 3), 135, dtype=np.uint8)
        self.image = self._rope_image((0, 225, 0))

    def _rope_image(self, color):
        image = self.blank.copy()
        points = np.array(
            [
                (140, 205),
                (143, 230),
                (151, 249),
                (164, 260),
                (178, 262),
                (193, 255),
                (203, 240),
                (208, 222),
            ],
            dtype=np.int32,
        )
        cv2.polylines(image, [points], False, color, 2)
        return image

    @staticmethod
    def _pose(lift=0, facing="right"):
        pose = [Landmark(160, 50, 1)] * 33
        toes = {"right": (167, 169), "left": (131, 141), None: (149, 155)}[facing]
        for index, x, y in (
            (11, 155, 65),
            (12, 165, 65),
            (23, 155, 165),
            (24, 165, 165),
            (29, 149, 258),
            (30, 155, 258),
            (31, toes[0], 265),
            (32, toes[1], 265),
        ):
            pose[index] = Landmark(x, y - lift, 1)
        return [pose]

    def _observe(self, ms, *, lift=0, segment=None, pose=True, facing="right"):
        seconds = ms / 1000
        frame = self.image
        if segment is not None:
            frame = self.image.copy()
            cv2.line(frame, *segment, (0, 225, 0), 2)
        self.session.add_frame(seconds, frame)
        if pose:
            self.session.add_pose(seconds, self._pose(lift, facing), seconds, image=frame)

    def _stand(self, start=10000, *, facing="right"):
        for ms in range(start, start + 801, 20):
            self._observe(ms, facing=facing)

    def _prepare(self, start=10000):
        self._stand(start)
        self.assertEqual(self.session.phase, "prep")
        self.assertEqual(self.session.remaining((start + 800) / 1000), 3)

    def _start(self):
        self._prepare()
        for ms in range(10820, 13800, 20):
            self._observe(ms)
            self.assertFalse(self.session.advance_preparation(ms / 1000))
        self.assertTrue(self.session.advance_preparation(13.8))
        self.assertEqual(self.session.started_at, 13.8)
        self.assertEqual(self.session.deadline, 73.8)
        self.assertEqual(self.session.count, 0)
        self.image = self.blank
        self._observe(13800)

    def test_manual_cutoff_can_use_post_cutoff_landing_and_rope_confirmation(self):
        self._start()
        # 过脚帧没有姿态结果，原始画面仍能与前后两帧的鞋底位置配对。
        self._observe(13820)
        self._observe(13840, lift=20, segment=((207, 225), (196, 250)))
        self._observe(13860, lift=20, segment=((146, 253), (174, 253)), pose=False)
        self.session.set_cutoff(13.87)
        self._observe(13880, lift=20, segment=((113, 227), (123, 251)))
        self._observe(13900, lift=20)
        self._observe(13920)
        self.assertEqual(self.session.remaining(13.91), 0)
        self.assertTrue(self.session.accepts_frame(14.20))
        self.assertFalse(self.session.accepts_frame(14.22))
        self.session.finish("early_stop", 14.30)
        self.assertEqual(self.session.count, 1)
        self.assertEqual(self.session.result.events[0].passage_ms, 60)
        self.assertEqual(self.session.elapsed(15), 0.07)
        self.assertEqual(self.session.reason, "early_stop")
        self.assertEqual(self.session.reviews, ())

    def test_stale_or_changed_standing_cancels_countdown(self):
        self._prepare()
        self.assertFalse(self.session.advance_preparation(12.06))
        self.assertEqual(self.session.phase, "waiting")
        self.assertIsNone(self.session.started_at)
        self.assertIsNone(self.session.detected_facing)
        self.assertIsNone(self.session.detected_rope_hue)
        for ms in range(12080, 12881, 20):
            self._observe(ms)
        self.assertEqual(self.session.phase, "prep")
        self.session.invalidate_camera()
        self.assertEqual(self.session.phase, "waiting")
        self.assertEqual(self.session.remaining(13), 60)
        self.assertTrue(self.session.accepts_frame(13))
        self._prepare(start=14000)

    def test_camera_change_after_start_keeps_original_cutoff(self):
        self._start()
        self.session.invalidate_camera()
        self.assertEqual(self.session.phase, "running")
        self.assertFalse(self.session.accepts_frame(15))
        self.assertIn("摄像头画面已改变，后续画面无法沿用本轮站姿校准", self.session.reviews)
        self.assertEqual(self.session.remaining(75), 0)
        self.session.finish("completed", 75)
        self.assertEqual(self.session.reason, "completed")
        self.assertEqual(self.session.elapsed(75), 60)
        self.assertIn("跳绳采集画面间隔过长", self.session.reviews)

    def test_standing_with_visible_rope_starts_countdown_automatically(self):
        self._prepare()
        self.assertEqual(
            (self.session.detected_facing, self.session.detected_rope_hue), ("right", 60)
        )
        self.assertEqual((self.session.facing, self.session.rope_hue), (None, None))
        self.assertEqual(self.session.count, 0)

    def test_unknown_facing_or_hue_has_separate_waiting_hints(self):
        self._stand(facing=None)
        self.assertEqual(self.session.phase, "waiting")
        self.assertIn("未识别到朝向", self.session.feedback)
        self.session.invalidate_camera()
        self.image = self.blank
        self._stand(start=11200)
        self.assertEqual(self.session.phase, "waiting")
        self.assertIn("未识别到绳色", self.session.feedback)

    def test_unstable_rope_color_does_not_start_countdown(self):
        red = self._rope_image((0, 0, 225))
        green = self.image
        for ms in range(10000, 11201, 20):
            self.image = red if (ms // 100) % 2 else green
            self._observe(ms)
        self.assertEqual(self.session.phase, "waiting")
        self.assertIn("未识别到绳色", self.session.feedback)

    def test_recognizes_left_facing_and_red_hue_across_zero(self):
        reds = []
        for hue in (178, 2):
            hsv = np.array([[[hue, 255, 225]]], dtype=np.uint8)
            color = tuple(int(value) for value in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])
            reds.append(self._rope_image(color))
        for ms in range(10000, 10801, 20):
            self.image = reds[(ms // 100) % 2]
            self._observe(ms, facing="left")
        self.assertEqual(self.session.phase, "prep")
        self.assertEqual(self.session.detected_facing, "left")
        self.assertIn(self.session.detected_rope_hue, (178, 179, 0, 1, 2))

    def test_changing_facing_cancels_automatic_countdown(self):
        self._prepare()
        self._observe(10820, facing="left")
        self.assertEqual(self.session.phase, "waiting")
        self.assertIn("朝向已改变", self.session.feedback)
        self.assertIsNone(self.session.detected_facing)

    def test_preflight_reports_stale_pose_while_waiting_for_rope(self):
        self.image = self.blank
        self._stand()
        for ms in range(10820, 11081, 20):
            self._observe(ms, pose=False)
            self.assertFalse(self.session.advance_preparation(ms / 1000))
        self.assertIn("姿态识别不连贯", self.session.feedback)
        self._stand(start=11100)
        self.assertIn("未识别到绳色", self.session.feedback)

    def test_preflight_blocks_insufficient_camera_and_pose_cadence(self):
        for ms in range(10000, 14001, 100):
            self._observe(ms)
        self.assertEqual(self.session.phase, "waiting")
        self.assertIn("摄像头画面不连贯", self.session.feedback)
        for ms in range(14200, 18201, 20):
            self._observe(ms, pose=ms % 100 == 0)
        self.assertEqual(self.session.phase, "waiting")
        self.assertIn("姿态识别不连贯", self.session.feedback)

    def test_preflight_blocks_a_view_without_floor_margin(self):
        self.image = self.image[:270]
        self._stand()
        self.assertEqual(self.session.phase, "waiting")
        self.assertIn("脚下取景不足", self.session.feedback)

    def test_manual_override_still_checks_framing_and_stability(self):
        self.image = self.blank
        self._stand()
        self.assertEqual(self.session.phase, "waiting")
        self.session.configure(facing=None, rope_hue=0)
        self._prepare(start=11200)
        self.assertEqual(self.session.detected_facing, "right")
        self.assertEqual(self.session.rope_hue, 0)
        self.assertEqual(self.session.reviews, ())
        with self.assertRaisesRegex(ValueError, "只能在开测确认阶段"):
            self.session.configure(facing="left", rope_hue=60)
