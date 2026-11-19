"""Exercise the calibrated pull-up region independently of the native detectors."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from sport_vision.exercises.pullup_session import PullUpConfig, PullUpSession
from sport_vision.exercises.situp_counter import Landmark
from sport_vision.vision.pullup_vision import BarLine, PullUpVision, validate_test_region


def athlete(x=455, *, raised=False, lift=0, grip=False):
    xy = {
        0: (0, 180),
        11: (-50, 220),
        12: (50, 220),
        13: (-60, 290),
        14: (60, 290),
        15: (-70, 360),
        16: (70, 360),
        23: (-40, 380),
        24: (40, 380),
        25: (-40, 470),
        26: (40, 470),
        27: (-40, 560),
        28: (40, 560),
        29: (-45, 560),
        30: (45, 560),
        31: (-30, 565),
        32: (30, 565),
    }
    if raised or grip:
        xy.update({13: (-60, 160), 15: (-70, 100)})
    if grip:
        xy.update({14: (60, 160), 16: (70, 100)})
    pose = [Landmark(0, 0, 0)] * 33
    for index, (dx, y) in xy.items():
        pose[index] = Landmark(x + dx, y if grip and index in (15, 16) else y - lift, 1)
    return pose


class PullUpRegionTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((660, 900, 3), np.uint8)
        self.region = (350, 60, 700, 630)
        self.line = BarLine(300, 100, 750, 100)
        self.vision = PullUpVision.__new__(PullUpVision)
        self.vision.config = PullUpConfig()
        self.vision.pose_detector = None
        self.vision.reset()
        self.vision.set_bar(self.line, self.frame, region=self.region)

    def observe(self, poses, now, *, running=False, chin=(455, 90)):
        left, top = 315, 3
        local_poses = [
            [Landmark(point.x - left, point.y - top, point.visibility) for point in pose]
            for pose in poses
        ]
        with (
            patch("sport_vision.vision.pullup_vision.detect_poses", return_value=local_poses),
            patch.object(self.vision, "_face", return_value=chin),
        ):
            return self.vision.observe(self.frame, round(now * 1000), now, running=running)

    def standing(self, *, lift=0):
        for index in range(4):
            observed = self.observe([athlete(lift=lift)], index / 10)
        return observed

    def test_region_validation_and_reset(self):
        self.assertEqual(
            validate_test_region((700, 630, 350, 60), self.frame, self.line), self.region
        )
        for invalid in (
            (350, 60, 360, 630),
            (350, 160, 700, 630),
            (10, 60, 100, 630),
            (350, 60, 901, 630),
            (350, float("nan"), 700, 630),
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.vision.set_bar(self.line, self.frame, region=invalid)
        self.vision.reset()
        self.assertEqual(self.vision.bar.region, self.region)

    def test_outside_raised_person_is_ignored_and_same_candidate_can_raise(self):
        passerby = athlete(780, raised=True)
        self.assertFalse(self.observe([passerby], 0).occupied)
        for index in range(1, 5):
            standing = self.observe([passerby, athlete()], index / 10)
        raised = self.observe([athlete(460, raised=True), passerby], 0.5)
        self.assertTrue(raised.raised)
        self.assertEqual(raised.target_id, standing.target_id)
        hanging = self.observe([athlete(grip=True, lift=30), passerby], 0.6)
        self.assertTrue(hanging.hanging)
        self.assertFalse(hanging.raised)
        self.assertEqual(hanging.target_id, standing.target_id)

    def test_direct_hang_after_standing_does_not_register_as_a_gesture(self):
        self.standing()
        observed = self.observe([athlete(grip=True, lift=30)], 0.4)
        self.assertTrue(observed.hanging)
        self.assertFalse(observed.raised)

    def test_gesture_after_stepping_back_prompts_and_starts_after_hanging(self):
        standing = self.standing(lift=-30)
        session = PullUpSession()
        self.assertEqual(session.feedback, "请在横杠下站稳，举手高过头顶并保持半秒")

        def feed(pose, first, stop):
            for index in range(first, stop):
                now = index / 10
                observed = self.observe([pose], now, chin=(455, 160))
                self.assertEqual(observed.target_id, standing.target_id)
                session.update(observed, now)
                session.advance_preparation(now)

        # In the original image, standing farther away raises both feet and hips.
        feed(athlete(raised=True), 4, 15)
        self.assertEqual(session.phase, "awaiting_bar")
        self.assertEqual(session.feedback, "请双手正握横杠，伸直双臂悬垂")
        self.assertEqual(session.drain_events(), [("prompt", "请双手正握横杠，伸直双臂悬垂")])
        feed(athlete(grip=True), 15, 28)
        self.assertEqual(session.phase, "awaiting_bar")
        feed(athlete(grip=True, lift=30), 28, 43)
        self.assertEqual(session.phase, "running")
        self.assertEqual(session.drain_events(), [("prepare", "预备"), ("start", "开始")])

    def test_short_lift_before_gripping_cannot_replace_standing_baseline(self):
        self.standing()
        for index in range(4, 7):
            observed = self.observe([athlete(raised=True, lift=30)], index / 10)
            self.assertFalse(observed.raised)
        self.assertTrue(self.observe([athlete(grip=True, lift=30)], 0.7).hanging)

    def test_hanging_uses_both_feet_and_near_straight_arms_without_face(self):
        self.standing()
        hanging = athlete(grip=True, lift=30)
        hanging[13] = Landmark(384, 130, 1)
        hanging[14] = Landmark(526, 130, 1)
        for index in (29, 32):
            point = hanging[index]
            hanging[index] = Landmark(point.x, point.y, 0.2)
        observed = self.observe([hanging], 0.4, chin=None)
        self.assertTrue(observed.hanging)
        self.assertFalse(observed.bottom)
        self.assertFalse(observed.valid)

        unsupported = hanging.copy()
        unsupported[31] = Landmark(425, 535, 0.2)
        self.assertFalse(self.observe([unsupported], 0.5, chin=None).hanging)
        bent = hanging.copy()
        bent[13] = Landmark(370, 130, 1)
        self.assertFalse(self.observe([bent], 0.6, chin=None).hanging)

    def test_foot_near_its_standing_position_blocks_hanging(self):
        self.standing()
        pose = athlete(grip=True, lift=30)
        pose[31] = athlete()[31]
        self.assertFalse(self.observe([pose], 0.4).hanging)

    def test_wrapped_hand_can_reach_bar_with_one_visible_finger_point(self):
        self.standing()
        pose = athlete(grip=True, lift=30)
        for wrist, finger in ((15, 17), (16, 20)):
            x = pose[wrist].x
            pose[wrist] = Landmark(x, 145, 1)
            pose[finger] = Landmark(x, 125, 1)
        observed = self.observe([pose], 0.4, chin=(455, 160))
        self.assertTrue(observed.valid)
        self.assertFalse(observed.released)

        pose[20] = Landmark(pose[20].x, 138, 1)
        self.assertFalse(self.observe([pose], 0.5, chin=(455, 160)).valid)

    def test_partial_intrusion_suspends_release_and_recovers_without_switching_target(self):
        standing = self.standing()
        partial = [Landmark(0, 0, 0)] * 33
        partial[15] = Landmark(685, 170, 1)
        blocked = self.observe([partial, athlete()], 0.4, running=True)
        self.assertFalse(blocked.released)
        self.assertFalse(blocked.fatal)
        self.assertEqual(blocked.target_id, standing.target_id)
        self.assertIsNone(self.vision.landmarks)
        recovered = self.observe([athlete(grip=True, lift=70)], 0.5, running=True)
        self.assertTrue(recovered.top)
        self.assertEqual(recovered.target_id, standing.target_id)

    def test_crossing_blocks_scoring_and_release_for_remainder_of_round(self):
        self.standing()
        blocked = self.observe([athlete(510), athlete()], 0.4, running=True)
        self.assertTrue(blocked.fatal)
        self.assertFalse(blocked.released)
        for index, pose in enumerate((athlete(510), athlete(grip=True, lift=70)), 5):
            with self.subTest(index=index):
                observed = self.observe([pose], index / 10, running=True)
                self.assertTrue(observed.fatal)
                self.assertFalse(observed.released)
                self.assertFalse(observed.top)

    def test_missing_running_identity_cannot_be_replaced(self):
        self.standing()
        self.assertTrue(self.observe([], 0.4, running=True).fatal)
        observed = self.observe([athlete()], 0.5, running=True)
        self.assertTrue(observed.fatal)
        self.assertFalse(observed.released)

    def test_before_start_a_lost_candidate_cannot_pass_its_identity_or_baseline_to_next(self):
        old = self.standing()
        self.observe([], 0.4)
        next_person = self.observe([athlete(grip=True, lift=30)], 0.5)
        self.assertIsNotNone(next_person.target_id)
        self.assertNotEqual(next_person.target_id, old.target_id)
        self.assertFalse(next_person.hanging)

    def test_both_detectors_use_crop_and_report_original_coordinates(self):
        self.standing()
        left, top = 315, 3
        width, height = 420, 657
        pose = athlete(grip=True, lift=70)
        local_pose = [Landmark(p.x - left, p.y - top, p.visibility) for p in pose]
        nose_x = (pose[0].x - left) / width
        nose_y = (pose[0].y - top) / height
        face = [SimpleNamespace(x=nose_x, y=nose_y)] * 478
        face[152] = SimpleNamespace(x=nose_x, y=(90 - top) / height)
        face[234] = SimpleNamespace(x=nose_x - 0.06, y=nose_y)
        face[454] = SimpleNamespace(x=nose_x + 0.06, y=nose_y)

        def detect_face(image, timestamp):
            self.assertEqual((image.height, image.width), (height, width))
            return SimpleNamespace(face_landmarks=[face])

        self.vision.face_detector = SimpleNamespace(detect_for_video=detect_face)
        with patch(
            "sport_vision.vision.pullup_vision.detect_poses", return_value=[local_pose]
        ) as detect:
            observed = self.vision.observe(self.frame, 400, 0.4, running=True)
        self.assertEqual(detect.call_args.args[1].shape[:2], (height, width))
        self.assertTrue(observed.top)
        self.assertEqual(self.vision.landmarks[0], pose[0])
        self.assertAlmostEqual(self.vision.chin[0], 455)
        self.assertAlmostEqual(self.vision.chin[1], 90)

    def test_gpu_pose_crop_and_resize_report_original_coordinates(self):
        frame = np.zeros((1320, 1800, 3), np.uint8)
        self.vision.set_bar(BarLine(600, 200, 1500, 200), frame, region=(700, 120, 1400, 1260))
        original = [Landmark(p.x * 2, p.y * 2, p.visibility) for p in athlete()]

        def detect_candidates(image, timestamp_ms, *, limit):
            height, width = image.shape[:2]
            self.assertEqual(max(height, width), 960)
            self.assertEqual(limit, 3)
            self.assertEqual(timestamp_ms, 1)
            return [
                [
                    Landmark((p.x - 630) * width / 840, (p.y - 6) * height / 1314, p.visibility)
                    for p in original
                ]
            ]

        self.vision._gpu_pose = SimpleNamespace(detect_candidates=detect_candidates)
        observed = self.vision.observe(frame, 1, 0.001)
        self.assertIsNotNone(observed.target_id)
        self.assertAlmostEqual(self.vision.landmarks[0].x, original[0].x)
        self.assertAlmostEqual(self.vision.landmarks[0].y, original[0].y)


if __name__ == "__main__":
    unittest.main()
