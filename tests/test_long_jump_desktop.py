"""离线跳远复核的后台分析、逐帧选点和继续复核。"""

import gc
import json
import os
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, get_ident
from time import monotonic, sleep
import unittest
from unittest.mock import patch

from sport_vision.application.long_jump_review import JumpReview, JumpReviewItem, manual_review
from sport_vision.vision.long_jump_calibration import MatCalibration
from tests.helpers.videos import make_video

os.environ.setdefault("QT_QPA_PLATFORM", "minimal" if os.name == "nt" else "offscreen")

try:
    from PySide6.QtCore import QCoreApplication, QEvent, QPoint, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from sport_vision.desktop.long_jump import LongJumpReviewDialog
    from sport_vision.desktop.widgets import video_rect

    QT_AVAILABLE = True
except ImportError:
    QT_AVAILABLE = False


@unittest.skipUnless(QT_AVAILABLE, "未安装桌面组件")
class LongJumpReviewDesktopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.owns_app = QApplication.instance() is None
        cls.app = QApplication.instance() or QApplication([])

    @classmethod
    def tearDownClass(cls):
        if cls.owns_app:
            import shiboken6

            QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
            gc.collect()
            shiboken6.delete(cls.app)
            cls.app = None

    def pump(self, condition):
        deadline = monotonic() + 3
        while monotonic() < deadline:
            self.app.processEvents()
            if condition():
                return
            sleep(0.005)
        self.fail("界面后台任务未在预期时间完成")

    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.output = self.directory / "自定义复核目录"
        self.video = self.directory / "海康录像.mp4"
        self.setup = self.directory / "标定.json"
        self.session = self.output / "jump-1"
        self.session.mkdir(parents=True)
        make_video(self.video)
        geometry = MatCalibration([(10, 42), (10, 72), (145, 72), (145, 42)], 250)
        self.review = JumpReview(
            self.video,
            self.session,
            geometry,
            (
                JumpReviewItem(1, 0.04, 0.14, 0.14, (65, 65), "near_foot_only"),
                JumpReviewItem(2, 0.30, None, 0.30, None, "landing_not_found"),
            ),
        )
        self.dialog = LongJumpReviewDialog(output=self.output)
        self.dialog.show()

    def tearDown(self):
        self.dialog.close()
        self.pump(lambda: not self.dialog.isVisible())
        self.dialog.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)

    def choose_inputs(self):
        with patch(
            "sport_vision.desktop.long_jump.QFileDialog.getOpenFileName",
            side_effect=[(str(self.video), ""), (str(self.setup), "")],
        ):
            self.dialog.choose_video.click()
            self.dialog.choose_setup.click()

    def wait_for_frame(self, timestamp):
        self.pump(lambda: not self.dialog.jobs.busy and self.dialog.frame is not None)
        self.assertAlmostEqual(self.dialog.frame[0], timestamp)

    def click_image_at(self, x, y):
        view = self.dialog.preview
        width, height = view.image.width(), view.image.height()
        area = video_rect(view.width(), view.height(), width, height)
        mapped_x = area.x() + (x - view.offset[0]) * area.width() / width
        mapped_y = area.y() + (y - view.offset[1]) * area.height() / height
        QTest.mouseClick(view, Qt.LeftButton, pos=QPoint(round(mapped_x), round(mapped_y)))

    def test_background_analysis_steps_and_saves_only_the_manual_choice(self):
        release = Event()
        self.addCleanup(release.set)
        calls = []

        def analyze(video, setup, *, output, progress):
            calls.append((video, setup, output, get_ident()))
            progress(0.37)
            release.wait(1.5)
            return self.review

        self.choose_inputs()
        with patch("sport_vision.desktop.long_jump.review_saved_setup", side_effect=analyze):
            self.dialog.start.click()
            self.pump(lambda: self.dialog.progress.value() == 37)
            self.assertTrue(self.dialog.progress.isVisible())
            self.assertFalse(self.dialog.start.isEnabled())
            self.assertFalse(self.dialog.confirm.isEnabled())
            self.assertEqual(calls[0][:3], (self.video, self.setup, self.output))
            self.assertNotEqual(calls[0][3], get_ident())
            release.set()
            self.wait_for_frame(0.14)

        self.assertIn("需要复核", self.dialog.attempts.item(0).text())
        self.assertEqual(self.dialog.preview.suggestion, (65, 65))
        self.assertFalse(self.dialog.confirm.isEnabled())
        self.dialog.next.click()
        self.wait_for_frame(0.16)
        self.assertIsNone(self.dialog.preview.suggestion)
        self.dialog.zoom.click()
        self.assertNotEqual(self.dialog.preview.offset, (0, 0))
        self.click_image_at(64, 63)
        self.assertTrue(self.dialog.confirm.isEnabled())

        self.dialog.previous.click()
        self.wait_for_frame(0.14)
        self.assertFalse(self.dialog.confirm.isEnabled())
        self.click_image_at(65, 65)
        self.dialog.confirm.click()
        self.pump(lambda: not self.dialog.jobs.busy)
        result = json.loads((self.session / "01-review.json").read_text(encoding="utf-8"))
        self.assertAlmostEqual(result["time"], 0.14)
        self.assertAlmostEqual(result["point"][0], 65, delta=0.3)
        self.assertAlmostEqual(result["point"][1], 65, delta=0.3)
        self.assertIn("已确认", self.dialog.attempts.item(0).text())
        self.assertFalse(self.dialog.confirm.isEnabled())

    def test_resume_and_skip_leave_the_unconfirmed_attempt_untouched(self):
        distance = manual_review(self.review, self.review.items[0], 0.16, (62, 65))
        calls = []

        def load(path):
            calls.append((path, get_ident()))
            return self.review

        with (
            patch("sport_vision.desktop.long_jump.load_jump_review", side_effect=load),
            patch(
                "sport_vision.desktop.long_jump.QFileDialog.getExistingDirectory",
                return_value=str(self.session),
            ),
        ):
            self.dialog.resume.click()
            self.wait_for_frame(0.30)
        self.assertEqual(calls[0][0], self.session)
        self.assertNotEqual(calls[0][1], get_ident())
        self.assertEqual(self.dialog.attempts.currentRow(), 1)
        self.assertIn("起跳帧", self.dialog.evidence.text())
        self.dialog.skip.click()
        self.assertIn("仍需复核", self.dialog.message.text())
        self.assertFalse((self.session / "02-review.json").exists())
        self.dialog.attempts.setCurrentRow(0)
        self.wait_for_frame(0.16)
        self.assertFalse(self.dialog.preview.selectable)
        self.assertEqual(self.dialog.preview.selected, (62, 65))
        self.assertIn(f"{distance:.1f} 厘米", self.dialog.attempts.item(0).text())
        self.assertIn("0.160 秒", self.dialog.evidence.text())
        self.dialog.takeoff.click()
        self.wait_for_frame(0.04)
        self.dialog.landing.click()
        self.wait_for_frame(0.16)

    def test_moved_calibration_remains_pending_and_disables_manual_measurement(self):
        moved_item = replace(self.review.items[0], evidence="calibration_changed", suggestion=None)
        review = replace(self.review, items=(moved_item, self.review.items[1]))
        self.choose_inputs()
        with patch("sport_vision.desktop.long_jump.review_saved_setup", return_value=review):
            self.dialog.start.click()
            self.wait_for_frame(0.14)
        self.assertIn("重新标定", self.dialog.evidence.text())
        self.assertIn("需要复核", self.dialog.attempts.item(0).text())
        self.click_image_at(65, 65)
        self.assertFalse(self.dialog.confirm.isEnabled())
        self.assertIsNone(self.dialog.point)
        self.dialog.next.click()
        self.wait_for_frame(0.16)
        self.dialog.skip.click()
        self.wait_for_frame(0.30)
        self.assertFalse((self.session / "01-review.json").exists())

    def test_new_calibration_from_the_selected_video_returns_its_path(self):
        self.assertFalse(self.dialog.new_setup.isEnabled())
        with patch(
            "sport_vision.desktop.long_jump.QFileDialog.getOpenFileName",
            return_value=(str(self.video), ""),
        ):
            self.dialog.choose_video.click()
        self.dialog.new_setup.click()
        child = self.dialog._calibration
        self.assertIsNotNone(child)
        self.assertEqual(child.video, self.video)
        self.assertFalse(self.dialog.choose_video.isEnabled())
        self.pump(lambda: child.freeze.isEnabled())
        child.saved.emit(self.setup)
        child.close()
        self.pump(lambda: self.dialog._calibration is None)
        self.assertEqual(self.dialog.setup.text(), str(self.setup))
        self.assertTrue(self.dialog.start.isEnabled())
