import unittest

from sport_vision.exercises.long_jump import JumpAttempt, JumpFoot, JumpObservation, detect_jumps


def observation(index, *feet):
    return JumpObservation(index, index * 0.08, feet)


class LongJumpTests(unittest.TestCase):
    def setUp(self):
        self.ready = JumpFoot(-5, 2, 0.9, True)
        self.takeoff = JumpFoot(8, 14, 0.9, False)
        self.airborne = JumpFoot(24, 22, 0.9, False)
        self.falling = JumpFoot(40, 14, 0.9, False)
        self.landed = JumpFoot(51, 0, 0.9, False)

    def test_detects_each_jump_and_returns_the_first_stable_landing(self):
        feet = [
            self.ready,
            self.ready,
            self.ready,
            self.takeoff,
            self.airborne,
            self.falling,
            self.landed,
            self.landed,
            self.landed,
        ]
        first = [observation(index, foot) for index, foot in enumerate(feet)]
        second = [observation(index + 20, foot) for index, foot in enumerate(feet)]
        self.assertEqual(
            detect_jumps(iter(first + second)),
            [JumpAttempt(first[3], first[6]), JumpAttempt(second[3], second[6])],
        )

    def test_occluded_landing_keeps_attempt_for_review(self):
        frames = [
            observation(0, self.ready),
            observation(1, self.ready),
            observation(2, self.ready),
            observation(3, self.takeoff),
            observation(4, self.airborne),
            observation(5),
            observation(6),
            observation(7),
            observation(8, self.landed),
            observation(9, self.landed),
        ]
        self.assertEqual(detect_jumps(frames), [JumpAttempt(frames[3], None)])

    def test_one_airborne_observation_and_a_late_visible_foot_requires_review(self):
        frames = [
            observation(0, self.ready),
            observation(1, self.ready),
            observation(2, self.ready),
            observation(3, self.takeoff),
            observation(4),
            observation(5),
            observation(6, self.landed),
            observation(7, self.landed),
        ]
        self.assertEqual(detect_jumps(frames), [JumpAttempt(frames[3], None)])

    def test_landing_can_be_located_when_descent_returns_after_early_frame_loss(self):
        frames = [
            observation(0, self.ready),
            observation(1, self.ready),
            observation(2, self.ready),
            observation(3, self.takeoff),
            observation(4),
            observation(5),
            observation(6, JumpFoot(27, 27, 0.9, False)),
            observation(7, JumpFoot(47, 17, 0.9, False)),
            observation(8, self.landed),
            observation(9, self.landed),
        ]
        self.assertEqual(detect_jumps(frames), [JumpAttempt(frames[3], frames[8])])

    def test_does_not_count_single_bad_point_during_visible_preparation(self):
        frames = [observation(index, self.ready) for index in range(15)]
        frames[4] = observation(4, self.takeoff)
        self.assertEqual(detect_jumps(frames), [])

    def test_one_bad_point_followed_by_preparation_is_not_a_jump_even_if_lost(self):
        frames = [observation(index, self.ready) for index in range(3)]
        frames += [
            observation(3, self.takeoff),
            observation(4, JumpFoot(-5, -14, 0.9, True)),
            observation(5, JumpFoot(-5, -5, 0.9, True)),
            observation(6),
            observation(7),
        ]
        self.assertEqual(detect_jumps(frames), [])

    def test_keeps_waiting_when_one_foot_stays_planted(self):
        frames = [observation(index, self.ready) for index in range(3)]
        frames += [
            observation(3, self.ready, self.takeoff),
            observation(4, self.ready, self.airborne),
            observation(5),
        ]
        self.assertEqual(detect_jumps(frames), [])

    def test_does_not_combine_sparse_standing_points_into_preparation(self):
        frames = [
            observation(0, self.ready),
            observation(4, self.ready),
            observation(5, self.takeoff),
            observation(6, self.airborne),
            observation(8, self.landed),
            observation(9, self.landed),
        ]
        self.assertEqual(detect_jumps(frames), [])

    def test_requires_two_recent_reliable_setup_observations(self):
        uncertain_start = JumpFoot(-5, 2, 0.4, True)
        frames = [
            observation(0, self.ready),
            observation(1, uncertain_start),
            observation(2, self.takeoff),
            observation(3, self.airborne),
            observation(5, self.landed),
            observation(6, self.landed),
        ]
        self.assertEqual(detect_jumps(frames), [])
