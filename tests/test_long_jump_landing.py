import unittest

import cv2
import numpy as np

from sport_vision.vision.long_jump_landing import LandingFrame, LandingRefinement, refine_landing


class LandingRefinementTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(21)
        self.shoe = rng.integers(20, 235, (38, 56, 3), dtype=np.uint8)

    def frames(self, points, *, hidden=(), blurred=()):
        samples = []
        for index, (x, y) in enumerate(points):
            image = np.full((160, 230, 3), 125, dtype=np.uint8)
            image[y - 32 : y + 6, x - 50 : x + 6] = self.shoe
            if index in blurred:
                image = cv2.GaussianBlur(image, (25, 25), 8)
            point = None if index in hidden else (x, y)
            samples.append(LandingFrame(index * 0.02, image, point))
        return samples

    def test_finds_first_supported_original_frame_despite_missing_later_contour(self):
        points = [(156, 72), (141, 83), (126, 92), (125, 93), (125, 93), (125, 93), (125, 93)]
        frames = self.frames(points, hidden=(4, 5))

        self.assertEqual(refine_landing(frames), LandingRefinement(0.04, (126, 92)))

        mirrored = [
            LandingFrame(
                frame.time,
                frame.image[:, ::-1],
                (229 - frame.contact[0], frame.contact[1]) if frame.contact else None,
            )
            for frame in frames
        ]
        self.assertEqual(refine_landing(mirrored), LandingRefinement(0.04, (103, 92)))

    def test_leaves_forward_slide_for_review_even_after_shoe_stops(self):
        points = [(156, 72), (141, 83), (130, 92), (121, 92), (121, 92), (121, 92), (121, 92)]

        self.assertIsNone(refine_landing(self.frames(points)))

    def test_leaves_persistent_blur_for_review(self):
        points = [(156, 72), (141, 83), (126, 92), (126, 92), (126, 92), (126, 92), (126, 92)]

        self.assertIsNone(refine_landing(self.frames(points, blurred=range(2, len(points)))))

    def test_requires_observed_approach_and_continuous_support(self):
        stationary = self.frames([(126, 92)] * 7)
        points = [(156, 72), (141, 83), (126, 92), (126, 92), (126, 92), (126, 92), (126, 92)]
        missing = self.frames(points, hidden=(3, 4, 5, 6))
        truncated = self.frames(points)[:5]
        gapped = self.frames(points)
        gapped[3] = LandingFrame(0.15, gapped[3].image, gapped[3].contact)

        for label, frames in (
            ("stationary", stationary),
            ("missing", missing),
            ("truncated", truncated),
            ("gapped", gapped),
        ):
            with self.subTest(label=label):
                self.assertIsNone(refine_landing(frames))
