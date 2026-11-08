"""Distinct marker pairs can coexist without accepting duplicate own IDs."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from gym_calibration import Calibration, _corners, _detector, _dictionary, _marker_ids


class CalibrationMarkerTests(unittest.TestCase):
    def frame(self, duplicate=False):
        frame = np.full((1200, 1200, 3), 255, dtype=np.uint8)
        ids = [0, 1, 2, 3] + ([2] if duplicate else [])
        for marker_id, (x, y) in zip(ids, [(80, 80), (300, 80), (80, 350), (300, 350), (600, 80)]):
            marker = cv2.aruco.generateImageMarker(_dictionary(), marker_id, 150)
            frame[y:y+150, x:x+150] = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)
        return frame

    def test_neighbor_marker_pair_is_ignored_but_duplicate_own_id_blocks(self):
        frame = self.frame()
        corners = _corners(_detector(), frame, (2, 3))
        self.assertIsNotNone(corners)
        calibration = Calibration(0, (1200, 1200), (900, 900, 1000, 1000),
                                  (800, 800, 1100, 1100), corners, (2, 3))
        self.assertIsNone(calibration.check(frame))
        self.assertIsNone(_corners(_detector(), self.frame(duplicate=True), (2, 3)))

    def test_ids_round_trip_and_legacy_configuration_defaults(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'calibration.json'
            corners = _corners(_detector(), self.frame(), (2, 3))
            original = Calibration(0, (1200, 1200), (900, 900, 1000, 1000),
                                   (800, 800, 1100, 1100), corners, (2, 3))
            original.save(path)
            self.assertEqual(Calibration.load(path).marker_ids, (2, 3))
            legacy = json.loads(path.read_text())
            del legacy['marker_ids']
            path.write_text(json.dumps(legacy))
            self.assertEqual(Calibration.load(path).marker_ids, (0, 1))

    def test_invalid_marker_pairs_are_rejected(self):
        for ids in ((0, 0), (-1, 2), (0, 50), (True, 1), ('2', 3), (1,)):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                _marker_ids(ids)
        self.assertEqual(_marker_ids([48, 49]), (48, 49))


if __name__ == '__main__':
    unittest.main()
