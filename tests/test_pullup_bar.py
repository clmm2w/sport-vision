"""Manual bar selection and its integration with the pull-up runner."""

from contextlib import ExitStack, nullcontext
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from sport_vision.vision.pullup_bar import SELECT_WINDOW, select_bar, selection_preview
from sport_vision.cli.pullup_demo import parse_args, run
from sport_vision.exercises.pullup_session import Observation
from sport_vision.vision.pullup_vision import BarLine, validate_test_region


class BarSelectionTests(unittest.TestCase):
    def select(self, frame, steps, current=None):
        callback = None

        def install(window, handler):
            nonlocal callback
            self.assertEqual(window, SELECT_WINDOW)
            callback = handler

        def key():
            actions, result = steps.pop(0)
            for event, x, y in actions:
                callback(event, x, y, 0, None)
            return result

        with ExitStack() as stack:
            stack.enter_context(patch("sport_vision.vision.pullup_bar.cv2.namedWindow"))
            stack.enter_context(
                patch("sport_vision.vision.pullup_bar.cv2.setMouseCallback", side_effect=install)
            )
            stack.enter_context(patch("sport_vision.vision.pullup_bar.cv2.imshow"))
            stack.enter_context(
                patch("sport_vision.vision.pullup_bar.cv2.getWindowProperty", return_value=1)
            )
            stack.enter_context(
                patch("sport_vision.vision.pullup_bar.cv2.waitKey", side_effect=lambda _: key())
            )
            destroy = stack.enter_context(patch("sport_vision.vision.pullup_bar.cv2.destroyWindow"))
            result = select_bar(frame, current)
            destroy.assert_called_once_with(SELECT_WINDOW)
            return result

    def test_resized_clicks_map_to_original_image_and_reverse_order_is_allowed(self):
        frame = np.zeros((1080, 1920, 3), np.uint8)
        _, (width, height) = selection_preview(frame)
        clicks = [(cv2.EVENT_LBUTTONDOWN, 900, 100), (cv2.EVENT_LBUTTONDOWN, 100, 105)]
        line = self.select(frame, [(clicks, 13)])
        self.assertAlmostEqual(line.x1, 100 * 1920 / width)
        self.assertAlmostEqual(line.y1, 105 * 1080 / height)
        self.assertAlmostEqual(line.x2, 900 * 1920 / width)
        self.assertAlmostEqual(line.y2, 100 * 1080 / height)

    def test_enter_cannot_confirm_a_missing_or_vertical_line(self):
        frame = np.zeros((480, 640, 3), np.uint8)
        steps = [
            ([], 13),
            ([(cv2.EVENT_LBUTTONDOWN, 100, 100)], 13),
            ([(cv2.EVENT_LBUTTONDOWN, 100, 200)], 13),
            ([], 27),
        ]
        self.assertIsNone(self.select(frame, steps))
        self.assertEqual(steps, [])

    def test_redraw_and_footer_clicks_do_not_accidentally_confirm_old_line(self):
        frame = np.zeros((480, 640, 3), np.uint8)
        current = BarLine(50, 100, 550, 100)
        steps = [
            ([], ord("r")),
            ([(cv2.EVENT_LBUTTONDOWN, 100, 490)], 13),
            ([(cv2.EVENT_LBUTTONDOWN, 60, 120), (cv2.EVENT_LBUTTONDOWN, 580, 124)], 13),
        ]
        self.assertEqual(self.select(frame, steps, current), BarLine(60, 120, 580, 124))
        self.assertEqual(steps, [])

    def test_cancel_keeps_existing_line_and_enter_can_reconfirm_it(self):
        frame = np.zeros((480, 640, 3), np.uint8)
        current = BarLine(50, 100, 550, 100)
        self.assertIsNone(self.select(frame, [([], ord("q"))], current))
        self.assertEqual(self.select(frame, [([], 13)], current), current)


class ManualBarRunnerTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.source = self.directory / "source.mp4"
        writer = cv2.VideoWriter(str(self.source), cv2.VideoWriter_fourcc(*"mp4v"), 10, (400, 640))
        self.assertTrue(writer.isOpened())
        for _ in range(25):
            writer.write(np.zeros((640, 400, 3), np.uint8))
        writer.release()
        self.line = BarLine(50, 100, 350, 100)

    def run_video(
        self,
        *,
        preview=False,
        coordinates=None,
        region=None,
        selected=None,
        keys=None,
        observations=None,
    ):
        bar = SimpleNamespace(line=None, region=None, failed=False)
        vision = SimpleNamespace(bar=bar, chin=None, landmarks=None)
        order = []

        def set_bar(line, frame, *, region=None):
            order.append("mark")
            self.assertEqual(frame.shape[:2], (640, 400))
            bar.line = line
            bar.region = validate_test_region(region, frame, line) if region is not None else None
            bar.failed = False

        def observe(*args, **kwargs):
            order.append("observe")
            self.assertIsNotNone(bar.line, "Inference must wait for teacher confirmation")
            return observations.pop(0) if observations else Observation(present=True, occupied=True)

        vision.set_bar = Mock(side_effect=set_bar)
        vision.observe = Mock(side_effect=observe)
        vision.reset = Mock()
        args = SimpleNamespace(
            camera=None,
            record=False,
            model=Path("pose"),
            face_model=Path("face"),
            silent=True,
            video=self.source,
            output=None,
            preview=preview,
            bar_line=coordinates,
            test_region=region,
        )
        with ExitStack() as stack:
            stack.enter_context(
                patch("sport_vision.cli.pullup_demo.PullUpVision", return_value=nullcontext(vision))
            )
            selector = stack.enter_context(
                patch("sport_vision.cli.pullup_demo.select_bar", side_effect=selected)
            )
            stack.enter_context(patch("sport_vision.cli.pullup_demo.open_preview"))
            stack.enter_context(patch("sport_vision.cli.pullup_demo.cv2.imshow"))
            stack.enter_context(patch("sport_vision.cli.pullup_demo.cv2.destroyAllWindows"))
            stack.enter_context(
                patch("sport_vision.cli.pullup_demo.cv2.getWindowProperty", return_value=1)
            )
            stack.enter_context(patch("sport_vision.cli.pullup_demo.cv2.waitKey", side_effect=keys))
            stack.enter_context(patch("builtins.print"))
            run(args)
        return vision, selector, order

    def test_headless_uses_explicit_line_before_first_inference(self):
        vision, selector, order = self.run_video(coordinates=(50, 100, 350, 100))
        self.assertEqual(order[:2], ["mark", "observe"])
        vision.set_bar.assert_called_once()
        selector.assert_not_called()

    def test_headless_applies_test_region_before_first_inference(self):
        region = (35, 60, 365, 620)
        vision, selector, order = self.run_video(coordinates=(50, 100, 350, 100), region=region)
        self.assertEqual(order[:2], ["mark", "observe"])
        self.assertEqual(vision.bar.region, region)
        selector.assert_not_called()

    def test_cancelling_initial_selection_exits_without_scoring(self):
        vision, selector, order = self.run_video(preview=True, selected=[None])
        selector.assert_called_once()
        vision.observe.assert_not_called()
        self.assertEqual(order, [])

    def test_prestart_b_changes_line_but_cancel_keeps_existing_calibration(self):
        updated = BarLine(40, 110, 360, 110)
        vision, selector, _ = self.run_video(
            preview=True, selected=[self.line, updated, None], keys=[ord("b"), ord("b"), 27]
        )
        self.assertEqual(selector.call_count, 3)
        self.assertEqual(vision.set_bar.call_count, 2)
        self.assertEqual(vision.bar.line, updated)

    def test_b_cannot_change_line_during_running_test(self):
        raised = Observation(present=True, occupied=True, raised=True, target_id=1)
        ready = Observation(
            present=True, occupied=True, valid=True, hanging=True, bottom=True, target_id=1
        )
        vision, selector, _ = self.run_video(
            preview=True,
            selected=[self.line],
            keys=[-1] * 21 + [ord("b"), 27],
            observations=[raised] * 6 + [ready] * 17,
        )
        selector.assert_called_once()
        vision.set_bar.assert_called_once()

    def test_invalid_cli_coordinates_fail_before_inference(self):
        for coordinates in ((50, 100, 450, 100), (100, 50, 100, 300), (50, 50, 60, 50)):
            with self.subTest(coordinates=coordinates), self.assertRaises(ValueError):
                self.run_video(coordinates=coordinates)
        for region in ((-1, 50, 360, 600), (30, 50, 450, 600), (30, 50, 30, 600)):
            with self.subTest(region=region), self.assertRaises(ValueError):
                self.run_video(coordinates=(50, 100, 350, 100), region=region)

    def test_cli_requires_mark_for_no_preview_and_rejects_nonfinite_coordinates(self):
        model = self.directory / "model.task"
        model.touch()
        common = [str(self.source), "--model", str(model), "--face-model", str(model)]
        with patch("sys.stderr", new=StringIO()):
            for flags in (
                ["--no-preview"],
                ["--bar-line", "nan", "10", "100", "10"],
                ["--test-region", "0", "0", "400", "inf"],
            ):
                with self.subTest(flags=flags), self.assertRaises(SystemExit):
                    parse_args(common + flags)
        args = parse_args(common + ["--no-preview", "--bar-line", "50", "100", "350", "100"])
        self.assertEqual(args.bar_line, [50, 100, 350, 100])


if __name__ == "__main__":
    unittest.main()
