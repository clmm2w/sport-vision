"""Speech completion, interruption and failure never block the camera loop."""

from io import StringIO
import base64
from queue import Queue
from threading import Event
import unittest
from unittest.mock import patch

from sport_vision.speech.situp_speech import CameraSpeech
from sport_vision.speech.windows_speech import WindowsSpeech


class StatusPipe:
    def __init__(self):
        self.items = Queue()

    def __iter__(self):
        while True:
            item = self.items.get()
            if item is None:
                return
            line, processed = item
            yield line + "\n"
            processed.set()

    def send(self, line):
        processed = Event()
        self.items.put((line, processed))
        if not processed.wait(2):
            raise AssertionError("Speech status reader did not process its message")

    def close(self):
        pass


class SpeechProcess:
    def __init__(self):
        self.stdout = StatusPipe()
        self.stdin = StringIO()

    def wait(self, timeout):
        self.stdout.items.put(None)
        return 0


class WindowsSpeechTests(unittest.TestCase):
    def backend(self):
        process = SpeechProcess()
        with (
            patch("sport_vision.speech.windows_speech.which", return_value="powershell.exe"),
            patch("sport_vision.speech.windows_speech.subprocess.Popen", return_value=process),
        ):
            backend = WindowsSpeech()
        self.addCleanup(backend.close)
        process.stdout.send("READY")
        return backend, process

    def test_cancelled_old_cue_cannot_mark_the_replacement_finished(self):
        backend, process = self.backend()
        backend.play("准备")
        backend.play("开始")
        process.stdout.send("DONE:1")
        self.assertTrue(backend.busy)
        process.stdout.send("ERROR:1")
        self.assertFalse(backend._failed)
        self.assertTrue(backend.busy)
        process.stdout.send("DONE:2")
        self.assertFalse(backend.busy)
        backend.wait(0)

    def test_worker_failure_releases_final_wait_and_disables_further_cues(self):
        backend, process = self.backend()
        backend.play("测试结束")
        with patch("sport_vision.speech.windows_speech.sys.stderr", new=StringIO()):
            process.stdout.send("ERROR")
        self.assertFalse(backend.busy)
        before = process.stdin.getvalue()
        backend.play("不应发送")
        self.assertEqual(process.stdin.getvalue(), before)
        backend.wait(0)

    def test_countdown_rate_does_not_change_start_counts_or_results(self):
        backend, process = self.backend()
        backend.play_countdown("5")
        backend.play("开始")
        backend.play("5")
        backend.play("测试完成")
        messages = [line.split("\t") for line in process.stdin.getvalue().splitlines()]
        self.assertEqual(messages[0], ["1", base64.b64encode(b"5").decode("ascii"), "4"])
        self.assertEqual([len(message) for message in messages], [3, 2, 2, 2])
        process.stdout.send("DONE:1")
        self.assertTrue(backend.busy)
        process.stdout.send("DONE:4")
        self.assertFalse(backend.busy)

    def test_broken_pipe_releases_busy_state(self):
        backend, process = self.backend()
        process.stdin.close()
        with patch("sport_vision.speech.windows_speech.sys.stderr", new=StringIO()):
            backend.play("开始")
        self.assertFalse(backend.busy)
        self.assertTrue(backend._failed)

    def test_stop_is_generation_tracked_and_never_speaks_an_empty_prompt(self):
        backend, process = self.backend()
        backend.play("3号未抱头")
        backend.stop()
        self.assertTrue(process.stdin.getvalue().endswith("2\t\n"))
        process.stdout.send("DONE:1")
        self.assertTrue(backend.busy)
        process.stdout.send("DONE:2")
        self.assertFalse(backend.busy)
        backend.play("测试结束")
        process.stdout.send("DONE:2")
        self.assertTrue(backend.busy)
        process.stdout.send("DONE:3")
        self.assertFalse(backend.busy)

    def test_camera_speech_routes_windows_cues_wait_and_cleanup(self):
        with (
            patch("sport_vision.speech.situp_speech.sys.platform", "win32"),
            patch("sport_vision.speech.situp_speech.WindowsSpeech") as factory,
        ):
            factory.return_value.busy = True
            with CameraSpeech() as speech:
                speech.play("开始测试")
                speech.play_countdown("5")
                self.assertTrue(speech.busy)
                speech.wait(3)
            factory.return_value.play.assert_called_once_with("开始测试")
            factory.return_value.play_countdown.assert_called_once_with("5")
            factory.return_value.wait.assert_called_once_with(3)
            factory.return_value.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
