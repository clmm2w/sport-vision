"""Timed camera scoring, late inference and result freezing regressions."""

import unittest

from situp_session import SitUpSession
from test_situp_counter import pose


class SitUpSessionTests(unittest.TestCase):
    def test_preparation_never_counts_and_restart_clears_quality(self):
        session = SitUpSession()
        session.start(0)
        for ts, frame in ((1, pose()), (1.1, pose()), (1.2, pose(up=True)), (1.3, pose(up=True))):
            self.assertEqual(session.update(frame, ts).result.count, 0)
        session.review("Multiple people detected")
        session.finish(now=2)
        result = session.snapshot(3)
        self.assertEqual(result.elapsed_seconds, 0)
        self.assertFalse(result.test_started)
        self.assertEqual(result.result.count, 0)
        self.assertTrue(session.start(4))
        self.assertEqual(session.snapshot(4).review_reasons, ())

    def test_gap_interrupts_pending_rep_and_requires_review(self):
        session = SitUpSession(prep_seconds=0)
        session.start_ready(0, pose())
        session.update(pose(up=True), 0.1)
        result = session.update(pose(up=True), 0.4)
        self.assertEqual(result.result.count, 0)
        self.assertIn("Frame gap", result.review_reasons)
        for ts, frame in ((.5, pose()), (.6, pose()), (.7, pose(up=True)), (.8, pose(up=True))):
            result = session.update(frame, ts)
        self.assertEqual(result.result.count, 1)
        self.assertIn("Frame gap", result.review_reasons)

    def test_deadline_excludes_late_frames_and_marks_missing_coverage(self):
        session = SitUpSession(prep_seconds=0, test_seconds=1)
        session.start_ready(0, pose())
        session.update(pose(up=True), .1)
        session.update(pose(up=True), .2)
        result = session.update(pose(), 1)
        self.assertEqual(result.phase, "finished")
        self.assertEqual(result.result.count, 1)
        self.assertEqual(result.end_reason, "completed")
        self.assertIn("Camera coverage lost near the deadline", result.review_reasons)
        frozen = session.update(pose(up=True), 1.1)
        self.assertEqual(frozen, result)

    def test_wall_clock_does_not_discard_predeadline_frame_during_inference(self):
        session = SitUpSession(prep_seconds=0, test_seconds=1)
        session.start_ready(0, pose())
        for ts in (.1, .2, .3, .4, .5, .6, .7):
            session.update(pose(), ts)
        session.update(pose(up=True), .8)
        pending = session.snapshot(1.01, finalize=False)
        self.assertEqual(pending.phase, "running")
        self.assertEqual(pending.remaining_seconds, 0)
        self.assertEqual(session.update(pose(up=True), .9).result.count, 1)
        result = session.update(pose(up=True), 1.1)
        self.assertEqual(result.phase, "finished")
        self.assertEqual(result.result.count, 1)
        self.assertEqual(result.review_reasons, ())

    def test_device_failure_preserves_confirmed_score_and_freezes_reason(self):
        session = SitUpSession(prep_seconds=0)
        session.start_ready(0, pose())
        session.update(pose(up=True), .1)
        session.update(pose(up=True), .2)
        session.review("Camera disconnected")
        session.finish("equipment_interrupted", .3)
        state = session.snapshot(10)
        session.finish("early_stop", 11)
        session.review("Later error")
        self.assertEqual(session.snapshot(12), state)
        self.assertEqual(state.result.count, 1)
        self.assertEqual(state.elapsed_seconds, .3)
        self.assertEqual(state.end_reason, "equipment_interrupted")
        self.assertEqual(state.review_reasons, ("Camera disconnected",))

    def test_duplicate_or_out_of_order_frame_cannot_add_count(self):
        session = SitUpSession(prep_seconds=0)
        session.start_ready(0, pose())
        session.update(pose(up=True), .1)
        session.update(pose(up=True), .1)
        session.update(pose(up=True), .05)
        self.assertEqual(session.snapshot(.1).result.count, 0)
        self.assertEqual(session.update(pose(up=True), .2).result.count, 1)

    def test_missing_start_coverage_is_not_reported_as_clean(self):
        session = SitUpSession(prep_seconds=0)
        session.start(0)
        state = session.update(pose(), .4)
        self.assertIn("Camera coverage lost near the start", state.review_reasons)
        self.assertTrue(state.test_started)

    def test_zero_score_can_complete_with_coverage(self):
        session = SitUpSession(prep_seconds=0, test_seconds=1)
        session.start_ready(0, pose())
        for tenth in range(1, 10):
            session.update(pose(), tenth / 10)
        result = session.snapshot(1)
        self.assertEqual(result.result.count, 0)
        self.assertEqual(result.review_reasons, ())
        self.assertEqual(result.end_reason, "completed")


if __name__ == "__main__":
    unittest.main()
