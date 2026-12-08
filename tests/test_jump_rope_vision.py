import unittest

import cv2
import numpy as np

from sport_vision.vision.jump_rope import RopePassage, RopePassageDetector

FEET = (160.0, 245.0)
RIGHT = ((207, 225), (196, 250))
UNDER = ((146, 253), (174, 253))
LEFT = ((113, 227), (123, 251))
GREEN = (0, 225, 0)


def _frame(*segments, color=GREEN, thickness=2):
    image = np.full((280, 320, 3), 135, dtype=np.uint8)
    image[260:] = 100
    cv2.rectangle(image, (149, 232), (171, 245), (45, 45, 45), -1)
    for start, finish in segments:
        cv2.line(image, start, finish, color, thickness)
    return image


def _detector(*, facing="right", rope_hue=60):
    return RopePassageDetector(floor_y=260, scale_px=100, facing=facing, rope_hue=rope_hue)


class RopePassageDetectorTests(unittest.TestCase):
    def test_foot_view_requires_the_same_full_crop_as_passage_detection(self):
        detector = _detector()
        image = _frame()
        self.assertTrue(detector.has_foot_view(image, (160, 260)))
        # 双脚仍在画面内，但画面下缘或两侧缺少检测区域。
        self.assertFalse(detector.has_foot_view(image[:264], (160, 260)))
        self.assertFalse(detector.has_foot_view(image, (80, 260)))
        self.assertFalse(detector.has_foot_view(image, (240, 260)))

    def test_detects_a_thin_line_across_front_under_and_behind_for_both_directions(self):
        for facing, front, behind in (("right", RIGHT, LEFT), ("left", LEFT, RIGHT)):
            with self.subTest(facing=facing):
                detector = _detector(facing=facing)
                self.assertIsNone(detector.observe(_frame(front), 0, FEET))
                self.assertIsNone(detector.observe(_frame(), 17, FEET))
                self.assertIsNone(detector.observe(_frame(UNDER), 34, FEET))
                self.assertEqual(detector.observe(_frame(behind), 51, FEET), RopePassage(0, 34, 51))
                self.assertIsNone(detector.observe(_frame(behind), 68, FEET))
                self.assertIsNone(detector.observe(_frame(front), 85, FEET))
                self.assertIsNone(detector.observe(_frame(UNDER), 102, FEET))
                self.assertEqual(
                    detector.observe(_frame(behind), 119, FEET), RopePassage(85, 102, 119)
                )

    def test_rejects_reverse_order_and_sequences_without_underfoot_evidence(self):
        for frames in ((LEFT, UNDER, RIGHT), (RIGHT, ((160, 225), (160, 255)), LEFT)):
            with self.subTest(frames=frames):
                detector = _detector()
                for index, segment in enumerate(frames):
                    self.assertIsNone(detector.observe(_frame(segment), index * 17, FEET))

    def test_rejects_line_above_sole_or_without_air_gap(self):
        above_sole = ((146, 239), (174, 239))
        for feet, segment in ((FEET, above_sole), ((160, 260), UNDER)):
            with self.subTest(feet=feet, segment=segment):
                detector = _detector()
                self.assertIsNone(detector.observe(_frame(RIGHT), 0, FEET))
                self.assertIsNone(detector.observe(_frame(segment), 17, feet))
                self.assertIsNone(detector.observe(_frame(LEFT), 34, FEET))

    def test_rejects_unordered_time_or_missing_frames_and_foot_geometry(self):
        for time, feet in ((0, FEET), (80, FEET), (17, None), (17, (15, 245))):
            with self.subTest(time=time, feet=feet):
                detector = _detector()
                self.assertIsNone(detector.observe(_frame(RIGHT), 0, FEET))
                self.assertIsNone(detector.observe(_frame(UNDER), time, feet))
                self.assertIsNone(detector.observe(_frame(LEFT), time + 17, FEET))

    def test_rejects_a_stale_front_even_with_consecutive_source_frames(self):
        detector = _detector()
        self.assertIsNone(detector.observe(_frame(RIGHT), 0, FEET))
        for time in range(17, 102, 17):
            self.assertIsNone(detector.observe(_frame(), time, FEET))
        self.assertIsNone(detector.observe(_frame(UNDER), 102, FEET))
        self.assertIsNone(detector.observe(_frame(LEFT), 119, FEET))

    def test_rejects_ambiguous_lines_wrong_color_or_thick_objects(self):
        for middle_frame in (
            _frame(UNDER, RIGHT),
            _frame(UNDER, color=(100, 100, 100)),
            _frame(UNDER, thickness=9),
        ):
            detector = _detector()
            self.assertIsNone(detector.observe(_frame(RIGHT), 0, FEET))
            self.assertIsNone(detector.observe(middle_frame, 17, FEET))
            self.assertIsNone(detector.observe(_frame(LEFT), 34, FEET))

    def test_requires_horizontal_motion_in_source_and_not_only_relative_to_feet(self):
        middle = ((160, 218), (160, 252))
        crossing = ((150, 253), (170, 253))
        detector = _detector()
        self.assertIsNone(detector.observe(_frame(middle), 0, (130, 245)))
        self.assertIsNone(detector.observe(_frame(crossing), 17, FEET))
        self.assertIsNone(detector.observe(_frame(middle), 34, (190, 245)))

    def test_custom_red_hue_accepts_color_near_the_upper_hue_boundary(self):
        red = (15, 0, 223)
        detector = _detector(rope_hue=0)
        self.assertIsNone(detector.observe(_frame(RIGHT, color=red), 0, FEET))
        self.assertIsNone(detector.observe(_frame(UNDER, color=red), 17, FEET))
        self.assertEqual(
            detector.observe(_frame(LEFT, color=red), 34, FEET), RopePassage(0, 17, 34)
        )
