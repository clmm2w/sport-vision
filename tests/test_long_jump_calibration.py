"""Verify mat-plane coordinates with distinct image and ground geometry."""

import unittest

from sport_vision.vision.long_jump_calibration import (
    MatCalibration,
    MatScaleLine,
    SegmentedMatCalibration,
)


class MatCalibrationTests(unittest.TestCase):
    def test_projective_mapping_preserves_longitudinal_distance_across_mat(self):
        def image_point(u, v):
            denominator = 1 + 0.18 * u - 0.12 * v
            return (1000 - 550 * u + 35 * v) / denominator, (500 + 6 * u + 150 * v) / denominator

        points = tuple(image_point(u, v) for u, v in ((0, 0), (0, 1), (1, 1), (1, 0)))
        calibration = MatCalibration(points, 250)
        self.assertEqual(calibration.points, points)
        for across in (0.05, 0.5, 0.95):
            with self.subTest(across=across):
                distance, lateral = calibration.project(image_point(0.6, across))
                self.assertAlmostEqual(distance, 150, places=4)
                self.assertAlmostEqual(lateral, across, places=5)

    def test_segment_uses_printed_distances(self):
        calibration = MatCalibration(((20, 10), (20, 70), (80, 70), (80, 10)), 160, start_cm=140)
        self.assertEqual(calibration.reference_cm, 160)
        self.assertEqual(calibration.start_cm, 140)
        self.assertEqual(calibration.project((65, 25)), (155, 0.25))

    def test_image_motion_increases_toward_jump_and_screen_top(self):
        points = ((100, 100), (100, 200), (500, 200), (500, 100))
        for direction in (1, -1):
            corners = tuple((direction * x, y) for x, y in points)
            with self.subTest(direction=direction):
                calibration = MatCalibration(corners, 200)
                self.assertEqual(calibration.image_motion((direction * 160, 120)), (30, 15))

    def test_invalid_click_order_and_coordinates(self):
        crossed = ((100, 100), (100, 200), (500, 100), (500, 200))
        line = ((100, 100), (200, 100), (300, 100), (400, 100))
        duplicate = ((100, 100), (100, 200), (500, 200), (500, 200))
        for points in (crossed, line, duplicate, line[:3], ((float("nan"), 0), *line[1:])):
            with self.subTest(points=points), self.assertRaisesRegex(ValueError, "标定点"):
                MatCalibration(points, 250)

    def test_invalid_interval_and_projection_across_the_horizon(self):
        corners = ((0, 0), (0, 1), (0.5, 0.5), (0.5, 0))
        for low, high in ((0, 0), (2, 1), (-1, 100), (0, float("inf"))):
            with self.subTest(low=low, high=high), self.assertRaisesRegex(ValueError, "刻度"):
                MatCalibration(corners, high, start_cm=low)
        calibration = MatCalibration(corners, 100)
        for point in ((1, 0.1), (1.01, 0.1)):
            with self.subTest(point=point), self.assertRaisesRegex(ValueError, "超出垫面"):
                calibration.project(point)
        with self.assertRaisesRegex(ValueError, "画面坐标"):
            calibration.project((100, float("nan")))

    def test_segmented_scale_uses_local_spacing_in_either_camera_direction(self):
        for direction in (-1, 1):
            with self.subTest(direction=direction):
                scale = SegmentedMatCalibration(
                    [
                        MatScaleLine(cm, (x * direction, 20), (x * direction, 100))
                        for cm, x in ((0, 0), (100, 100), (250, 400))
                    ]
                )
                for x, expected in ((50, 50), (100, 100), (250, 175), (400, 250), (420, 260)):
                    distance, lateral = scale.project((x * direction, 60))
                    self.assertAlmostEqual(distance, expected, places=4)
                    self.assertAlmostEqual(lateral, 0.5, places=5)

    def test_segmented_scale_rejects_interleaving_and_wrong_units(self):
        start = MatScaleLine(0, (0, 10), (0, 80))
        end = MatScaleLine(250, (400, 10), (400, 80))
        for line in (
            MatScaleLine(100, (450, 10), (450, 80)),
            MatScaleLine(270, (200, 10), (200, 80)),
            MatScaleLine(100, (200, 80), (200, 10)),
        ):
            with self.subTest(line=line), self.assertRaises(ValueError):
                SegmentedMatCalibration((start, line, end))
