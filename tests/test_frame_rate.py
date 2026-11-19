"""接收事件和识别事件分别计数，断流后不保留旧帧率。"""

import unittest

from sport_vision.common.frame_rate import FrameRate


class FrameRateTests(unittest.TestCase):
    def test_fifty_received_frames_and_ten_results_are_independent(self):
        received, inferred = FrameRate(), FrameRate()
        for i in range(101):
            received.record(100 + i / 50)
            if i % 5 == 0:
                inferred.record(100 + i / 50)
        self.assertAlmostEqual(received.value(102), 50)
        self.assertAlmostEqual(inferred.value(102), 10)

    def test_stale_events_reset_to_zero_and_new_stream_does_not_mix(self):
        rate = FrameRate()
        for i in range(20):
            rate.record(100 + i * 0.02)
        self.assertEqual(rate.value(102), 0)
        rate.reset()
        rate.record(200)
        self.assertEqual(rate.value(200), 0)
        rate.record(200.1)
        self.assertAlmostEqual(rate.value(200.1), 10)

    def test_clock_reset_and_empty_window_are_safe(self):
        rate = FrameRate()
        self.assertEqual(rate.value(0), 0)
        rate.record(100)
        rate.record(99)
        self.assertEqual(rate.value(99), 0)
