import unittest

import cv2
import numpy as np

from sport_vision.vision.long_jump_alignment import capture_alignment, check_alignment
from sport_vision.vision.long_jump_calibration import MatCalibration


def _mat_scene():
    frame = np.full((340, 640, 3), 42, np.uint8)
    frame[100:265, 90:575] = 85
    for x in range(100, 565, 5):
        long_tick = x % 50 == 0
        start_y, end_y = (115, 237) if long_tick else (133, 218)
        cv2.line(frame, (x, start_y), (x, end_y), (105, 163, 178), 1)
        if long_tick:
            label = str((x - 100) // 2)
            cv2.putText(frame, label, (x - 10, 112), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (160,) * 3)
            cv2.putText(frame, label, (x - 10, 253), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (160,) * 3)
    corners = [(100, 110), (100, 230), (560, 230), (560, 110)]
    geometry = MatCalibration(corners, 250)
    for x, y in corners:
        frame[y - 4 : y + 5, x - 5 : x + 6] = 250
    return frame, geometry


class MatAlignmentTests(unittest.TestCase):
    def test_checks_movement_from_printed_texture_independently_of_tape(self):
        frame, geometry = _mat_scene()
        patches = capture_alignment(frame, geometry)
        self.assertGreaterEqual(len(patches), 6)

        for x, y in geometry.points:
            x, y = round(x), round(y)
            frame[y - 4 : y + 5, x - 5 : x + 6] = 85
        brighter = cv2.convertScaleAbs(frame, alpha=0.9, beta=20)
        success, encoded = cv2.imencode(".jpg", brighter, [cv2.IMWRITE_JPEG_QUALITY, 65])
        self.assertTrue(success)
        changed_tape_and_exposure = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        self.assertEqual(check_alignment(changed_tape_and_exposure, patches), "aligned")

        for dx, dy, expected in ((2, -1, "aligned"), (8, -6, "moved")):
            with self.subTest(dx=dx, dy=dy):
                matrix = np.float32([[1, 0, dx], [0, 1, dy]])
                translated = cv2.warpAffine(changed_tape_and_exposure, matrix, frame.shape[1::-1])
                self.assertEqual(check_alignment(translated, patches), expected)

    def test_requires_multiple_distributed_uncovered_regions(self):
        frame, geometry = _mat_scene()
        patches = capture_alignment(frame, geometry)
        partly_covered = frame.copy()
        partly_covered[95:265, 285:410] = 95
        self.assertEqual(check_alignment(partly_covered, patches), "aligned")

        partly_covered[185:265] = 95
        self.assertEqual(check_alignment(partly_covered, patches), "unverified")
        self.assertEqual(check_alignment(frame, ()), "unverified")

    def test_repeating_stripes_do_not_imply_alignment(self):
        frame, geometry = _mat_scene()
        repeated = np.tile(np.array([125, 125, 90, 90, 90], dtype=np.uint8), 128)
        frame[:] = repeated[None, :, None]
        self.assertEqual(capture_alignment(frame, geometry), ())
