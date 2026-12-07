import unittest

import cv2
import numpy as np

from sport_vision.application.long_jump import suggest_landing_contact
from sport_vision.exercises.long_jump import JumpAttempt, JumpFoot, JumpObservation
from sport_vision.vision.long_jump_calibration import MatCalibration
from sport_vision.vision.long_jump_contact import find_shoe_contact


class ShoeContactTests(unittest.TestCase):
    def setUp(self):
        self.background = np.full((200, 240, 3), (85, 110, 125), dtype=np.uint8)
        self.heel = (126.0, 118.0)
        self.toe = (75.0, 118.0)

    def test_finds_sole_beyond_landmark_towards_rear(self):
        frame = self.background.copy()
        cv2.rectangle(frame, (65, 111), (151, 132), (126, 62, 210), -1)
        cv2.rectangle(frame, (112, 50), (142, 114), (230, 216, 220), -1)

        point = find_shoe_contact(frame, self.background, self.heel, self.toe)

        self.assertIsNotNone(point)
        x, y = point
        self.assertAlmostEqual(x, 151, delta=1)
        self.assertAlmostEqual(y, 132, delta=2)

        mirror_x = frame.shape[1] - 1
        mirrored = find_shoe_contact(
            frame[:, ::-1],
            self.background[:, ::-1],
            (mirror_x - self.heel[0], self.heel[1]),
            (mirror_x - self.toe[0], self.toe[1]),
        )
        self.assertEqual(mirrored, (mirror_x - x, y))

    def test_suggests_visible_sole_just_beyond_the_near_calibration_line(self):
        frame = self.background.copy()
        cv2.rectangle(frame, (65, 111), (151, 132), (126, 62, 210), -1)
        foot = JumpFoot(100, 0, 0.95, False, self.heel, self.toe, 0)
        attempt = JumpAttempt(JumpObservation(0, 0.0, ()), JumpObservation(10, 0.4, (foot,)), foot)

        for near_y in (106, 101):
            with self.subTest(near_y=near_y):
                geometry = MatCalibration([(210, 0), (210, near_y), (20, near_y), (20, 0)], 250)
                point = suggest_landing_contact(attempt, frame, self.background, geometry)
                if near_y == 106:
                    self.assertIsNotNone(point)
                    self.assertGreater(geometry.project(point)[1], 1)
                else:
                    self.assertIsNone(point)

    def test_uses_lightness_for_achromatic_shoe_and_background(self):
        background = np.full_like(self.background, 120)
        frame = background.copy()
        cv2.rectangle(frame, (65, 111), (147, 132), (23, 23, 23), -1)

        point = find_shoe_contact(frame, background, self.heel, self.toe)

        self.assertIsNotNone(point)
        self.assertAlmostEqual(point[0], 147, delta=1)
        self.assertAlmostEqual(point[1], 132, delta=2)

    def test_rejects_unchanged_or_broadly_darkened_mat(self):
        shadow = self.background // 2
        for frame in (self.background, shadow):
            with self.subTest(shadow=frame is shadow):
                self.assertIsNone(find_shoe_contact(frame, self.background, self.heel, self.toe))

    def test_rejects_truncated_contour_and_unusable_anchors(self):
        frame = self.background.copy()
        cv2.rectangle(frame, (65, 111), (220, 132), (126, 62, 210), -1)
        self.assertIsNone(find_shoe_contact(frame, self.background, self.heel, self.toe))
        self.assertIsNone(find_shoe_contact(frame, self.background[:-1], self.heel, self.toe))
        for heel in ((75.0, 130.0), (float("nan"), 118.0), (260.0, 118.0)):
            with self.subTest(heel=heel):
                self.assertIsNone(find_shoe_contact(frame, self.background, heel, self.toe))
