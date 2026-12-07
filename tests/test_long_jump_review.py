from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from sport_vision.application.long_jump_review import (
    build_jump_review,
    load_jump_review,
    manual_review,
    read_manual_contact,
    review_status,
)
from sport_vision.cli.long_jump import main
from sport_vision.common.ui_text import put_text
from sport_vision.exercises.long_jump import JumpAttempt, JumpObservation
from sport_vision.media.playback import VideoPlayback
from sport_vision.vision.long_jump_calibration import (
    MatCalibration,
    MatScaleLine,
    SegmentedMatCalibration,
)
from sport_vision.vision.long_jump_landing import LandingRefinement
from tests.helpers.videos import make_video


class JumpReviewTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.video = self.root / "跳远录像.mp4"
        make_video(self.video)
        self.geometry = MatCalibration(((18, 30), (18, 83), (142, 83), (142, 30)), 250)
        self.measurement = SegmentedMatCalibration(
            (
                MatScaleLine(50, (45, 30), (45, 83)),
                MatScaleLine(150, (100, 30), (100, 83)),
                MatScaleLine(250, (142, 30), (142, 83)),
            )
        )
        self.refined = LandingRefinement(0.26, (89.0, 70.0))
        self.coarse_point = (91.0, 71.0)

    def build_review(self, progress=None):
        attempts = [
            JumpAttempt(JumpObservation(4, 0.08, ()), JumpObservation(14, 0.28, ())),
            JumpAttempt(JumpObservation(17, 0.34, ()), JumpObservation(22, 0.44, ())),
            JumpAttempt(JumpObservation(25, 0.50, ()), None),
        ]

        def analyze(video, geometry, *, model, progress):
            if progress is not None:
                progress(0.5)
            return attempts

        with (
            VideoPlayback(self.video) as player,
            patch("sport_vision.application.long_jump_review.analyze_jumps", side_effect=analyze),
            patch(
                "sport_vision.application.long_jump_review.refine_landing_contact",
                side_effect=(self.refined, None),
            ),
            patch(
                "sport_vision.application.long_jump_review.suggest_landing_contact",
                return_value=self.coarse_point,
            ),
        ):
            first = player.next_frame()
            return build_jump_review(
                self.video,
                player,
                first[1],
                self.geometry,
                self.measurement,
                output=self.root / "待复核",
                progress=progress,
            )

    def test_export_keeps_coarse_frames_with_refined_or_manual_review_time(self):
        updates = []
        with patch("sport_vision.application.long_jump_review.put_text", wraps=put_text) as draw:
            review = self.build_review(updates.append)

        first, second, third = review.items
        self.assertEqual(
            (first.takeoff_time, first.landing_time, first.review_time), (0.08, 0.28, 0.26)
        )
        self.assertEqual((first.suggestion, first.evidence), (self.refined.point, "near_foot_only"))
        self.assertEqual((second.landing_time, second.review_time), (0.44, 0.44))
        self.assertEqual(
            (second.suggestion, second.evidence), (self.coarse_point, "unclear_landing")
        )
        self.assertEqual(
            (third.takeoff_time, third.landing_time, third.review_time), (0.50, None, 0.50)
        )
        self.assertEqual((third.suggestion, third.evidence), (None, "landing_not_found"))
        self.assertEqual([review_status(review, item) for item in review.items], ["review"] * 3)
        self.assertEqual(updates, sorted(updates))
        self.assertEqual((updates[0], updates[-1]), (0.45, 1.0))

        self.assertIn("待人工确认", draw.call_args_list[0].args[1])
        self.assertEqual(draw.call_args_list[1].args[1], "该帧鞋底候选，触地待复核")
        self.assertFalse((review.directory / "03-landing.png").exists())
        self.assertFalse((review.directory / "03-contact-candidate.png").exists())
        with VideoPlayback(self.video) as player:
            coarse_frame = player.seek(first.landing_time)[1]
            refined_frame = player.seek(first.review_time)[1]
            missing_landing_frame = player.seek(third.review_time)[1]

        def read_image(name):
            file = review.directory / name
            return cv2.imdecode(np.frombuffer(file.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)

        np.testing.assert_array_equal(read_image("01-landing.png"), coarse_frame)
        np.testing.assert_array_equal(read_image("03-takeoff.png"), missing_landing_frame)
        marked = read_image("01-contact-candidate.png")
        np.testing.assert_array_equal(marked[-5:], refined_frame[-5:])
        self.assertFalse(np.array_equal(marked[:50], refined_frame[:50]))
        self.assertEqual(tuple(marked[70, 89]), (0, 165, 255))

    def test_session_round_trip_preserves_video_items_and_measurement(self):
        review = self.build_review()
        loaded = load_jump_review(review.directory)
        self.assertEqual((loaded.video, loaded.directory), (self.video.resolve(), review.directory))
        self.assertEqual(loaded.items, review.items)
        self.assertEqual(loaded.measurement.lines, self.measurement.lines)
        stored = json.loads((review.directory / "session.json").read_text(encoding="utf-8"))
        self.assertEqual(stored["version"], 1)
        self.assertEqual(stored["attempts"][0]["suggestion"], list(self.refined.point))
        self.assertNotIn("distance_cm", stored["attempts"][0])
        self.assertFalse(list(review.directory.glob("*-review.json")))

    def test_manual_review_rejects_out_of_range_points_without_saving(self):
        review = self.build_review()
        item = review.items[0]
        for point, message in (((18, 65), "超出所选刻度范围"), ((80, 6), "超出所选垫面宽度")):
            with self.subTest(point=point), self.assertRaisesRegex(ValueError, message):
                manual_review(review, item, 0.26, point)
        self.assertEqual(review_status(review, item), "review")
        self.assertFalse((review.directory / "01-review.json").exists())

    def test_manual_confirmation_survives_reopening_and_cannot_be_replaced(self):
        review = self.build_review()
        item = review.items[0]
        point = (84.0, 69.0)
        distance = manual_review(review, item, 0.27, point)
        self.assertAlmostEqual(distance, 50 + (84 - 45) / (100 - 45) * 100)
        record = review.directory / "01-review.json"
        stored = record.read_bytes()
        self.assertEqual(
            json.loads(stored),
            {"status": "confirmed", "time": 0.27, "point": list(point), "distance_cm": distance},
        )
        reopened = load_jump_review(review.directory)
        self.assertEqual(review_status(reopened, reopened.items[0]), "confirmed")
        self.assertEqual(review_status(reopened, reopened.items[1]), "review")
        contact = read_manual_contact(reopened, reopened.items[0])
        self.assertEqual(
            (contact.time, contact.point, contact.distance_cm), (0.27, point, distance)
        )
        self.assertIsNone(read_manual_contact(reopened, reopened.items[1]))
        with self.assertRaisesRegex(ValueError, "该跳次已有人工复核记录"):
            manual_review(reopened, reopened.items[0], 0.30, (90.0, 73.0))
        self.assertEqual(record.read_bytes(), stored)

    def test_visible_mat_movement_preserves_the_video_but_disables_measurement(self):
        with patch(
            "sport_vision.application.long_jump_review.check_alignment",
            side_effect=("aligned", "moved", "aligned", "aligned", "aligned"),
        ):
            review = self.build_review()
        first = review.items[0]
        self.assertEqual((first.evidence, first.suggestion), ("calibration_changed", None))
        self.assertTrue((review.directory / "01-landing.png").is_file())
        self.assertEqual(review_status(review, first), "review")
        with self.assertRaisesRegex(ValueError, "重新标定"):
            manual_review(review, first, 0.28, (89.0, 70.0))

    def test_cli_skip_and_reopen_preserve_pending_and_confirmed_items(self):
        review = self.build_review()
        arguments = ["--review-dir", str(review.directory)]
        visited = []
        choices = iter(("skip", (84.0, 69.0), None, (85.0, 70.0), "skip"))

        def select(window, player, frame, prompts, *, suggestion, allow_skip):
            self.assertTrue(allow_skip)
            self.assertIn("逐帧核对两脚、落地后滑动和撑地", prompts[0])
            visited.append((frame[0], suggestion))
            choice = next(choices)
            if isinstance(choice, tuple):
                return frame, (choice,)
            return choice

        output = StringIO()
        with patch("sport_vision.cli.long_jump.select_video_points", side_effect=select):
            with redirect_stdout(output):
                self.assertEqual(main(arguments), 0)
            self.assertEqual(
                [review_status(review, item) for item in review.items],
                ["review", "confirmed", "review"],
            )
            self.assertTrue((review.directory / "02-manual-distance.png").is_file())
            with redirect_stdout(output):
                self.assertEqual(main(arguments), 0)

        self.assertEqual(
            visited,
            [
                (0.26, self.refined.point),
                (0.44, self.coarse_point),
                (0.50, None),
                (0.26, self.refined.point),
                (0.50, None),
            ],
        )
        self.assertEqual(
            [review_status(review, item) for item in review.items],
            ["confirmed", "confirmed", "review"],
        )
        self.assertIn("手点测距", output.getvalue())
        self.assertIn("第 2 跳，起跳 0.340 秒，已确认", output.getvalue())
        self.assertIn("第 3 跳需要复核", output.getvalue())
