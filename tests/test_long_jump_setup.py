from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from sport_vision.application.long_jump_setup import JumpSetup, load_jump_setup, save_jump_setup
from sport_vision.vision.long_jump_calibration import (
    MatCalibration,
    MatScaleLine,
    SegmentedMatCalibration,
)


class JumpSetupTests(unittest.TestCase):
    def test_file_preserves_measurement_and_only_reuses_it_when_aligned(self):
        image = np.random.default_rng(22).integers(20, 210, (200, 420), dtype=np.uint8)
        lines = (
            MatScaleLine(0, (40, 40), (40, 140)),
            MatScaleLine(100, (160, 40), (160, 140)),
            MatScaleLine(250, (370, 40), (370, 140)),
        )
        geometry = MatCalibration((lines[0].far, lines[0].near, lines[-1].near, lines[-1].far), 250)
        measurement = SegmentedMatCalibration(lines)
        setup = JumpSetup.from_frame(image, geometry, measurement)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "垫面标定.json"
            save_jump_setup(path, setup)
            with self.assertRaises(FileExistsError):
                save_jump_setup(path, setup)
            loaded = load_jump_setup(path)

        self.assertEqual(loaded.geometry.points, geometry.points)
        self.assertEqual(loaded.measurement.lines, lines)
        self.assertAlmostEqual(loaded.measurement.project((230, 90))[0], 150)
        self.assertEqual(loaded.alignment(image), "aligned")
        self.assertEqual(loaded.alignment(np.roll(image, 8, axis=1)), "moved")
        self.assertEqual(loaded.alignment(np.zeros_like(image)), "unverified")
        self.assertEqual(loaded.alignment(image[:-1]), "size_changed")

    def test_profile_without_a_reference_fails_clearly(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "标定.json"
            path.write_text('{"version":1,"size":[420,200]}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "标定文件内容无效"):
                load_jump_setup(path)
