"""Test visible sit-up region selection without opening native GUI windows."""

import unittest
from unittest.mock import patch

import cv2
import numpy as np

from sport_vision.vision.situp_region import CameraRegion, SELECT_WINDOW


class CameraRegionTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((480, 640, 3), dtype=np.uint8)

    def select(self, rectangle):
        with (
            patch("sport_vision.vision.situp_region.cv2.namedWindow") as opened,
            patch("sport_vision.vision.situp_region.cv2.resizeWindow"),
            patch(
                "sport_vision.vision.situp_region.cv2.selectROI", return_value=rectangle
            ) as selector,
            patch("sport_vision.vision.situp_region.cv2.destroyWindow") as destroyed,
        ):
            region = CameraRegion.select(self.frame)
        return region, opened, selector, destroyed

    def test_default_bounds_match_fixed_camera_view(self):
        region = CameraRegion.default(self.frame)
        self.assertEqual(region.frame_size, (640, 480))
        self.assertEqual(region.motion_zone, (25, 96, 614, 470))
        self.assertEqual(region.hip_zone, (128, 168, 512, 432))
        self.assertTrue(region.matches(self.frame))

    def test_selected_area_uses_frame_coordinates_and_inset_hip_zone(self):
        region, opened, selector, destroyed = self.select((60, 120, 500, 300))
        self.assertEqual(region, CameraRegion((640, 480), (60, 120, 560, 420), (61, 121, 559, 419)))
        opened.assert_called_once_with(SELECT_WINDOW, cv2.WINDOW_NORMAL)
        self.assertEqual(selector.call_args.args[0], SELECT_WINDOW)
        self.assertFalse(selector.call_args.kwargs["showCrosshair"])
        self.assertFalse(selector.call_args.kwargs["fromCenter"])
        self.assertFalse(selector.call_args.kwargs["printNotice"])
        destroyed.assert_called_once_with(SELECT_WINDOW)

    def test_selection_does_not_modify_live_source_frame(self):
        source = self.frame.copy()
        self.select((10, 20, 600, 400))
        np.testing.assert_array_equal(self.frame, source)

    def test_cancel_returns_none_and_closes_only_selection_window(self):
        region, _, _, destroyed = self.select((0, 0, 0, 0))
        self.assertIsNone(region)
        destroyed.assert_called_once_with(SELECT_WINDOW)

    def test_rejects_small_or_out_of_bounds_selection_and_closes_window(self):
        rectangles = (
            (1, 1, 19, 20),
            (1, 1, 20, 19),
            (-1, 1, 50, 50),
            (620, 10, 21, 50),
            (10, 470, 50, 20),
            (10, 10, -20, 50),
            (0.5, 1, 50, 50),
        )
        for rectangle in rectangles:
            with (
                self.subTest(rectangle=rectangle),
                patch("sport_vision.vision.situp_region.cv2.namedWindow"),
                patch("sport_vision.vision.situp_region.cv2.resizeWindow"),
                patch("sport_vision.vision.situp_region.cv2.selectROI", return_value=rectangle),
                patch("sport_vision.vision.situp_region.cv2.destroyWindow") as destroyed,
            ):
                with self.assertRaises(ValueError):
                    CameraRegion.select(self.frame)
                destroyed.assert_called_once_with(SELECT_WINDOW)

    def test_accepts_minimum_area_and_frame_edge(self):
        region, _, _, _ = self.select((620, 460, 20, 20))
        self.assertEqual(region.motion_zone, (620, 460, 640, 480))
        self.assertEqual(region.hip_zone, (621, 461, 639, 479))

    def test_resolution_change_requires_a_new_region(self):
        region = CameraRegion.default(self.frame)
        self.assertFalse(region.matches(np.zeros((480, 641, 3), dtype=np.uint8)))
        self.assertFalse(region.matches(np.zeros((481, 640, 3), dtype=np.uint8)))
        self.assertFalse(region.matches(np.zeros((0, 0, 3), dtype=np.uint8)))
        self.assertFalse(region.matches(None))

    def test_draw_shows_one_outline_and_adjust_label(self):
        region = CameraRegion.default(self.frame)
        with (
            patch("sport_vision.vision.situp_region.cv2.rectangle") as rectangle,
            patch("sport_vision.vision.situp_region.put_text") as text,
        ):
            region.draw(self.frame)
        rectangle.assert_called_once()
        self.assertIs(rectangle.call_args.args[0], self.frame)
        self.assertEqual(rectangle.call_args.args[1:3], ((25, 96), (613, 469)))
        text.assert_called_once()
        self.assertEqual(text.call_args.args[1], "测试区 | R：调整")

    def test_draw_rejects_a_mismatched_frame(self):
        region = CameraRegion.default(self.frame)
        with self.assertRaisesRegex(ValueError, "分辨率已改变"):
            region.draw(np.zeros((240, 320, 3), dtype=np.uint8))

    def test_direct_construction_validates_zones(self):
        bad_regions = (
            ((640, 480), (-1, 0, 640, 480), (1, 1, 639, 479)),
            ((640, 480), (0, 0, 640, 480), (0, 0, 640, 480)),
            ((640, 480), (20, 20, 100, 100), (0, 0, 100, 100)),
            ((0, 480), (0, 0, 100, 100), (1, 1, 99, 99)),
        )
        for values in bad_regions:
            with self.subTest(values=values), self.assertRaises(ValueError):
                CameraRegion(*values)

    def test_empty_or_tiny_frame_cannot_produce_a_default_region(self):
        for shape in ((0, 640, 3), (480, 0, 3), (10, 10, 3)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                CameraRegion.default(np.zeros(shape, dtype=np.uint8))

    def test_selector_exception_still_closes_its_window(self):
        with (
            patch("sport_vision.vision.situp_region.cv2.namedWindow"),
            patch("sport_vision.vision.situp_region.cv2.resizeWindow"),
            patch(
                "sport_vision.vision.situp_region.cv2.selectROI",
                side_effect=cv2.error("selection failed"),
            ),
            patch("sport_vision.vision.situp_region.cv2.destroyWindow") as destroyed,
        ):
            with self.assertRaises(cv2.error):
                CameraRegion.select(self.frame)
        destroyed.assert_called_once_with(SELECT_WINDOW)


if __name__ == "__main__":
    unittest.main()
