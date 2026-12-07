import unittest
from unittest.mock import Mock, patch

import numpy as np

from sport_vision.application.long_jump_refinement import refine_landing_contact
from sport_vision.exercises.long_jump import JumpAttempt, JumpFoot, JumpObservation
from sport_vision.media.playback import VideoPlayback
from sport_vision.vision.long_jump_calibration import MatCalibration
from sport_vision.vision.long_jump_landing import LandingRefinement


class LongJumpRefinementTests(unittest.TestCase):
    def setUp(self):
        self.background = np.zeros((300, 450, 3), dtype=np.uint8)
        self.calibration = MatCalibration(((55, 100), (55, 245), (395, 245), (395, 100)), 250)
        self.heel = (247.0, 206.0)
        self.toe = (218.0, 208.0)
        self.foot = JumpFoot(130, 0, 0.93, False, self.heel, self.toe, 0)
        self.takeoff = JumpObservation(20, 1.65, ())
        self.landing = JumpObservation(40, 2.0, (self.foot,))
        self.attempt = JumpAttempt(self.takeoff, self.landing, self.foot)

    def playback(self, timestamps):
        frames = [
            (time, np.full_like(self.background, index)) for index, time in enumerate(timestamps)
        ]
        player = Mock(spec=VideoPlayback)
        player.seek.return_value = frames[0]
        player.next_frame.side_effect = [*frames[1:], None]
        return player

    @patch("sport_vision.application.long_jump_refinement.refine_landing")
    @patch("sport_vision.application.long_jump_refinement.find_shoe_contact")
    def test_preserves_native_timestamps_and_returns_source_pixel(self, finder, refine):
        player = self.playback((1.83, 1.84, 1.911, 2.0, 2.076, 2.12, 2.121))

        def find(image, background, heel, toe):
            self.assertEqual(image.shape, background.shape)
            self.assertLess(image.shape[1], self.background.shape[1])
            self.assertLess(image.shape[0], self.background.shape[0])
            self.assertEqual((heel[0] - toe[0], heel[1] - toe[1]), (29.0, -2.0))
            return None if image[0, 0, 0] == 1 else (heel[0] + 2, heel[1] + 7)

        def finish(frames):
            self.assertEqual([frame.time for frame in frames], [1.84, 1.911, 2.0, 2.076, 2.12])
            self.assertIsNone(frames[0].contact)
            self.assertEqual(frames[1].image[0, 0, 0], 2)
            return LandingRefinement(frames[1].time, frames[1].contact)

        finder.side_effect = find
        refine.side_effect = finish
        result = refine_landing_contact(player, self.attempt, self.background, self.calibration)
        self.assertEqual(result, LandingRefinement(1.911, (249.0, 213.0)))
        self.assertAlmostEqual(player.seek.call_args.args[0], 1.84)

    @patch("sport_vision.application.long_jump_refinement.refine_landing")
    @patch("sport_vision.application.long_jump_refinement.find_shoe_contact")
    def test_missing_coarse_shoe_evidence_keeps_manual_review(self, finder, refine):
        player = self.playback((1.96, 1.98, 2.0, 2.02, 2.04))
        finder.side_effect = lambda image, _, heel, toe: (
            None if image[0, 0, 0] == 2 else (heel[0], heel[1])
        )
        self.assertIsNone(
            refine_landing_contact(player, self.attempt, self.background, self.calibration)
        )
        refine.assert_not_called()

    def test_does_not_decode_a_window_when_landing_is_missing(self):
        player = Mock(spec=VideoPlayback)
        attempt = JumpAttempt(self.takeoff, None)
        self.assertIsNone(
            refine_landing_contact(player, attempt, self.background, self.calibration)
        )
        player.seek.assert_not_called()
