import gc
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import get_ident
from time import monotonic, sleep
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "minimal" if os.name == "nt" else "offscreen")

try:
    import numpy as np
    from PySide6.QtCore import QCoreApplication, QEvent, QPoint, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QDialog

    from sport_vision.application.long_jump_setup import JumpSetup, load_jump_setup
    from sport_vision.desktop.long_jump_calibration import JumpCalibrationDialog
    from sport_vision.desktop.widgets import video_rect

    QT_AVAILABLE = True
except ImportError:
    QT_AVAILABLE = False


@unittest.skipUnless(QT_AVAILABLE, "未安装桌面组件")
class JumpCalibrationDesktopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.owns_app = QApplication.instance() is None
        cls.app = QApplication.instance() or QApplication([])

    @classmethod
    def tearDownClass(cls):
        if cls.owns_app:
            import shiboken6

            cls.app.closeAllWindows()
            cls.app.processEvents()
            QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
            gc.collect()
            shiboken6.delete(cls.app)
            cls.app = None

    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.decoder_threads = []
        self.close_threads = []
        rng = np.random.default_rng(15)
        self.images = [rng.integers(20, 210, (200, 420, 3), dtype=np.uint8) for _ in range(3)]
        owner = self

        class Decoder:
            metadata = {"duration": 0.12}
            index = 0

            def seek(self, seconds):
                owner.decoder_threads.append(get_ident())
                self.index = round(seconds / 0.04)
                return self.index * 0.04, owner.images[self.index]

            def next_frame(self):
                return self.seek((self.index + 1) * 0.04) if self.index < 2 else None

            def close(self):
                owner.close_threads.append(get_ident())

        self.enterContext(
            patch("sport_vision.media.playback.VideoPlayback", return_value=Decoder())
        )
        self.dialog = JumpCalibrationDialog(self.directory / "原始录像.mp4")
        self.dialog.show()
        self.wait(lambda: self.dialog.freeze.isEnabled())

    def tearDown(self):
        self.dialog.close()
        self.wait(lambda: self.dialog.player.jobs.stopped)
        self.dialog.deleteLater()
        self.app.processEvents()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)

    def wait(self, ready):
        deadline = monotonic() + 3
        while monotonic() < deadline:
            self.app.processEvents()
            if ready():
                return
            sleep(0.005)
        self.fail("标定窗口的后台任务未在预期时间完成")

    def click_point(self, x, y):
        preview = self.dialog.preview
        width, height = preview.image.width(), preview.image.height()
        area = video_rect(preview.width(), preview.height(), width, height)
        left, top = preview.offset
        position = QPoint(
            round(area.left() + (x - left) * area.width() / width),
            round(area.top() + (y - top) * area.height() / height),
        )
        QTest.mouseClick(preview, Qt.LeftButton, Qt.NoModifier, position)

    def test_saves_locked_timestamp_and_full_image_points_in_background(self):
        dialog = self.dialog
        player = dialog.player
        player.next_button.click()
        self.wait(lambda: player.position == 0.04)
        dialog.freeze.click()
        self.assertFalse(player.next_button.isEnabled())
        player._positioned((0.08, self.images[2]), None)
        self.assertEqual(player.position, 0.04)
        for point in ((40, 40), (40, 140), (370, 140), (370, 40)):
            self.click_point(*point)

        dialog.zoom.setChecked(True)
        self.assertNotEqual(dialog.preview.offset, (0, 0))
        for cm, x in ((150, 235), (100, 160)):
            dialog.scale_cm.setValue(cm)
            dialog.add_scale.click()
            self.assertFalse(dialog.save_button.isEnabled())
            self.click_point(x, 40)
            self.click_point(x, 140)

        written = []
        dialog.saved.connect(written.append)
        path = self.directory / "跳远标定.json"
        create_setup = JumpSetup.from_frame
        save_threads = []

        def check_frame(frame, geometry, measurement, *, reference_time):
            save_threads.append(get_ident())
            self.assertIs(frame, self.images[1])
            return create_setup(frame, geometry, measurement, reference_time=reference_time)

        with (
            patch.object(JumpSetup, "from_frame", side_effect=check_frame),
            patch(
                "sport_vision.desktop.long_jump_calibration.QFileDialog.getSaveFileName",
                return_value=(str(path.with_suffix("")), ""),
            ),
        ):
            dialog.save_button.click()
            self.wait(lambda: dialog.result() == QDialog.Accepted)

        self.assertEqual(written, [path])
        self.assertEqual(len(self.close_threads), 1)
        self.assertTrue(self.decoder_threads and save_threads)
        self.assertNotIn(get_ident(), self.decoder_threads + save_threads + self.close_threads)
        setup = load_jump_setup(path)
        self.assertEqual(setup.reference_time, 0.04)
        lines = setup.measurement.lines
        self.assertEqual([line.distance_cm for line in lines], [0, 100, 150, 250])
        np.testing.assert_allclose(lines[1].far, (160, 40), atol=0.5)
        np.testing.assert_allclose(lines[1].near, (160, 140), atol=0.5)

    def test_changing_reference_frame_clears_points_and_cancel_releases_decoder(self):
        dialog = self.dialog
        dialog.freeze.click()
        self.click_point(40, 40)
        self.assertIn("近端", dialog.message.text())
        dialog.undo.click()
        self.assertIn("远端", dialog.message.text())
        self.click_point(40, 42)
        dialog.freeze.click()
        self.assertFalse(dialog.preview.corners)
        self.assertTrue(dialog.player.next_button.isEnabled())
        dialog.player.next_button.click()
        self.wait(lambda: dialog.player.position == 0.04)
        dialog.freeze.click()
        self.assertIn("远端", dialog.message.text())
        self.assertFalse(dialog.save_button.isEnabled())
        dialog.reject()
        self.wait(lambda: not dialog.isVisible())
        self.assertEqual(len(self.close_threads), 1)

    def test_existing_file_stays_intact_and_points_are_kept(self):
        dialog = self.dialog
        dialog.freeze.click()
        for point in ((40, 40), (40, 140), (370, 140), (370, 40)):
            self.click_point(*point)
        path = self.directory / "已有标定.json"
        path.write_text("旧标定", encoding="utf-8")

        dialog._save(path)
        self.wait(lambda: dialog.save_button.isEnabled())

        self.assertIn("文件已存在", dialog.message.text())
        self.assertEqual(len(dialog.preview.corners), 4)
        self.assertEqual(path.read_text(encoding="utf-8"), "旧标定")
