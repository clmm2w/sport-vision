import unittest

from sport_vision.exercises.jump_rope import (
    JumpRopeConfig,
    JumpRopeCounter,
    JumpRopePose,
    RopePassage,
)


def submit_jump(counter: JumpRopeCounter, start_ms: int = 0) -> None:
    for offset, hip, foot in (
        (0, 0, 0),
        (20, 0.012, 0.025),
        (45, 0.026, 0.050),
        (70, 0.018, 0.028),
        (90, 0.002, 0),
    ):
        counter.observe_pose(JumpRopePose(start_ms + offset, hip, foot))


class JumpRopeCounterTests(unittest.TestCase):
    def test_async_evidence_confirms_one_complete_cycle(self):
        counter = JumpRopeCounter()
        counter.observe_rope(RopePassage(40, 0.81))
        submit_jump(counter)

        self.assertEqual(counter.advance(60).count, 0)
        result = counter.advance(90)

        self.assertEqual((result.count, result.candidate_count, result.review_count), (1, 1, 0))
        self.assertEqual(result.review_reasons, ())
        (event,) = result.events
        self.assertEqual((event.takeoff_ms, event.landing_ms, event.passage_ms), (14, 84, 40))
        self.assertEqual(event.status, "confirmed")

    def test_unconfirmed_elevation_is_kept_for_review(self):
        for confidence in (None, 0.25):
            with self.subTest(confidence=confidence):
                counter = JumpRopeCounter()
                submit_jump(counter)
                if confidence is not None:
                    counter.observe_rope(RopePassage(45, confidence))

                result = counter.advance(90)

                self.assertEqual(
                    (result.count, result.candidate_count, result.review_count), (0, 1, 1)
                )
                (event,) = result.events
                self.assertEqual(event.status, "review")
                self.assertEqual(event.passage_ms, None if confidence is None else 45)
                self.assertEqual(result.review_reasons, (event.reason,))

    def test_repeated_rope_observations_for_one_passage_only_count_once(self):
        counter = JumpRopeCounter()
        submit_jump(counter)
        counter.observe_rope(RopePassage(38, 0.70))
        counter.observe_rope(RopePassage(52, 0.91))

        result = counter.advance(90)

        self.assertEqual(result.count, 1)
        self.assertEqual(result.events[0].passage_ms, 52)

    def test_distinct_second_passage_in_single_jump_requires_review(self):
        counter = JumpRopeCounter()
        submit_jump(counter)
        counter.observe_rope(RopePassage(22))
        counter.observe_rope(RopePassage(70))

        result = counter.advance(90)

        self.assertEqual((result.count, result.candidate_count, result.review_count), (0, 1, 1))
        self.assertIn("一次跳跃出现多个过绳信号", result.review_reasons)

    def test_rope_evidence_cannot_be_reused_by_next_jump(self):
        counter = JumpRopeCounter()
        submit_jump(counter)
        counter.observe_rope(RopePassage(84))
        for timestamp, hip, foot in ((110, 0.014, 0.025), (130, 0.025, 0.05), (160, 0, 0)):
            counter.observe_pose(JumpRopePose(timestamp, hip, foot))

        result = counter.advance(160)

        self.assertEqual((result.count, result.candidate_count, result.review_count), (1, 2, 1))
        self.assertIsNone(result.events[1].passage_ms)

    def test_passage_outside_estimated_flight_requires_review(self):
        for timestamp in (13, 85):
            with self.subTest(timestamp=timestamp):
                counter = JumpRopeCounter()
                submit_jump(counter)
                counter.observe_rope(RopePassage(timestamp))

                result = counter.advance(90)

                self.assertEqual(
                    (result.count, result.candidate_count, result.review_count), (0, 1, 1)
                )
                self.assertEqual(result.events[0].passage_ms, timestamp)
                self.assertIn("过绳与起落的先后不清楚", result.review_reasons)

    def test_grounded_swing_and_foot_motion_without_hip_rise_do_not_count(self):
        counter = JumpRopeCounter()
        for timestamp, foot in ((0, 0), (30, 0), (60, 0.03), (90, 0.05), (120, 0)):
            counter.observe_pose(JumpRopePose(timestamp, 0, foot))
        for timestamp in (20, 77):
            counter.observe_rope(RopePassage(timestamp))

        result = counter.advance(120)

        self.assertEqual((result.count, result.candidate_count, result.review_count), (0, 0, 0))

    def test_missing_pose_discards_pending_jump_and_requires_observed_ground(self):
        counter = JumpRopeCounter()
        for row in (
            (0, 0, 0),
            (20, 0.02, 0.03),
            (40, None, 0.05),
            (60, 0.04, 0.04),
            (80, 0, 0),
        ):
            counter.observe_pose(JumpRopePose(*row))
        counter.observe_rope(RopePassage(35))
        submit_jump(counter, 95)
        counter.observe_rope(RopePassage(136))

        result = counter.advance(185)

        self.assertEqual((result.count, result.candidate_count, result.review_count), (1, 1, 1))
        self.assertIsNone(result.events[0].landing_ms)
        self.assertIn("跳绳时人体关键点不可用", result.review_reasons)

    def test_long_implicit_gap_cannot_connect_takeoff_and_landing(self):
        counter = JumpRopeCounter()
        for row in ((0, 0, 0), (30, 0.02, 0.04), (140, 0, 0)):
            counter.observe_pose(JumpRopePose(*row))
        counter.observe_rope(RopePassage(50))

        result = counter.advance(140)

        self.assertEqual((result.count, result.candidate_count, result.review_count), (0, 0, 1))
        self.assertIn("跳绳采集画面间隔过长", result.review_reasons)

    def test_unobservable_round_and_caller_issue_are_reported_without_fabricating_events(self):
        counter = JumpRopeCounter()
        counter.report_issue("绳迹采集缺失")
        counter.report_issue("绳迹采集缺失")

        result = counter.finish(250)

        self.assertEqual(result.events, ())
        self.assertEqual(result.review_reasons, ("绳迹采集缺失", "跳绳采集画面间隔过长"))

    def test_finish_allows_postroll_landing_but_rejects_cutoff_passage(self):
        for timestamp, expected in ((49, 1), (50, 0), (51, 0)):
            with self.subTest(timestamp=timestamp):
                counter = JumpRopeCounter()
                submit_jump(counter)
                counter.observe_rope(RopePassage(timestamp))
                self.assertEqual(counter.advance(45).count, 0)

                result = counter.finish(50)

                self.assertEqual(result.count, expected)
                self.assertEqual(result.candidate_count, 1)
                self.assertEqual(result.events[0].landing_ms, 84)

    def test_finish_does_not_start_a_candidate_after_deadline(self):
        counter = JumpRopeCounter()
        submit_jump(counter, 55)
        counter.observe_rope(RopePassage(99))

        self.assertEqual(counter.finish(50).events, ())

    def test_preparation_jump_is_not_counted(self):
        counter = JumpRopeCounter()
        submit_jump(counter, -30)
        counter.observe_rope(RopePassage(15))
        submit_jump(counter, 85)
        counter.observe_rope(RopePassage(123))

        self.assertEqual(counter.finish(190).count, 1)
        self.assertEqual(counter.result.events[0].passage_ms, 123)

    def test_finish_keeps_confirmed_events_and_reports_unclosed_last_jump(self):
        counter = JumpRopeCounter()
        submit_jump(counter)
        counter.observe_rope(RopePassage(35))
        counter.observe_pose(JumpRopePose(110, 0.014, 0.03))
        counter.observe_rope(RopePassage(114))

        result = counter.finish(120)

        self.assertEqual((result.count, result.candidate_count, result.review_count), (1, 1, 1))
        self.assertEqual(result.events[1].reason, "结束附近的跳跃缺少完整落地画面")
        self.assertEqual(counter.finish(120), result)
        with self.assertRaises(RuntimeError):
            counter.observe_rope(RopePassage(121))

    def test_observation_order_is_checked_against_each_stream_and_watermark(self):
        counter = JumpRopeCounter()
        counter.observe_pose(JumpRopePose(30, 0, 0))
        counter.observe_rope(RopePassage(10))
        with self.assertRaises(ValueError):
            counter.observe_rope(RopePassage(10))
        counter.advance(20)
        with self.assertRaises(ValueError):
            counter.observe_rope(RopePassage(15))
        with self.assertRaises(ValueError):
            counter.finish(20)
        with self.assertRaises(ValueError):
            counter.advance(19)

    def test_threshold_configuration_is_validated(self):
        with self.assertRaises(ValueError):
            JumpRopeConfig(landing_foot_height=0.05)
        with self.assertRaises(ValueError):
            JumpRopeConfig(min_airborne_ms=400)
        with self.assertRaises(ValueError):
            JumpRopeConfig(min_rope_confidence=float("nan"))
