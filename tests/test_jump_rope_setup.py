import unittest

import cv2
import numpy as np

from sport_vision.exercises.situp_counter import Landmark
from sport_vision.vision.jump_rope_setup import detect_facing, detect_rope_hue


def _pose(left_shift, right_shift, *, visibility=1.0):
    landmarks = [Landmark(160, 50, 1)] * 33
    landmarks[29] = Landmark(149, 258, 1)
    landmarks[30] = Landmark(155, 258, 1)
    landmarks[31] = Landmark(149 + left_shift, 265, visibility)
    landmarks[32] = Landmark(155 + right_shift, 265, visibility)
    return landmarks


def _image():
    return np.full((300, 320, 3), 135, dtype=np.uint8)


def _draw_rope(image, color, *, shift=0, thickness=2):
    rope = np.array(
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
    rope[:, 0] += shift
    cv2.polylines(image, [rope], False, color, thickness)


def _hue(image):
    return detect_rope_hue(image, feet=(160, 265), floor_y=265, scale_px=100)


class JumpRopeSetupTests(unittest.TestCase):
    def test_facing_requires_two_visible_shoes_pointing_the_same_way(self):
        self.assertEqual(detect_facing(_pose(18, 14), 100), "right")
        self.assertEqual(detect_facing(_pose(-18, -14), 100), "left")
        for shifts in ((18, -14), (1, 3), (float("nan"), 14)):
            with self.subTest(shifts=shifts):
                self.assertIsNone(detect_facing(_pose(*shifts), 100))
        self.assertIsNone(detect_facing(_pose(18, 14, visibility=0.2), 100))

    def test_rope_color_uses_the_thin_hanging_curve_instead_of_background(self):
        image = _image()
        cv2.rectangle(image, (75, 211), (130, 266), (0, 0, 220), -1)
        cv2.line(image, (77, 266), (235, 266), (240, 0, 0), 1)
        _draw_rope(image, (0, 220, 0))
        self.assertEqual(_hue(image), 60)

    def test_can_detect_red_across_the_hue_boundary(self):
        image = _image()
        _draw_rope(image, (15, 0, 223))
        self.assertEqual(_hue(image), 178)

    def test_missing_or_ambiguous_hanging_rope_provides_no_color(self):
        image = _image()
        self.assertIsNone(_hue(image))
        _draw_rope(image, (0, 220, 0), thickness=8)
        self.assertIsNone(_hue(image))
        left, right = _image(), _image()
        _draw_rope(left, (0, 220, 0), shift=-62)
        _draw_rope(right, (240, 0, 0), shift=33)
        self.assertEqual(_hue(left), 60)
        self.assertEqual(_hue(right), 120)
        _draw_rope(left, (240, 0, 0), shift=33)
        self.assertIsNone(_hue(left))
