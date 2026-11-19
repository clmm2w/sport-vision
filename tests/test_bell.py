"""钟声音频可解码，播放不阻塞计时线程，故障可诊断。"""

from io import BytesIO
from threading import Event
import unittest
import wave
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sport_vision.speech.bell import DeadlineBell, _play, bell_wave


class BellTests(unittest.TestCase):
    def test_windows_playback_supports_python_without_snd_sync_constant(self):
        play = Mock()
        with patch.dict(
            "sys.modules", winsound=SimpleNamespace(PlaySound=play, SND_MEMORY=4, SND_NODEFAULT=2)
        ):
            _play(b"wav")
        play.assert_called_once_with(b"wav", 6)

    def test_generated_bell_is_non_silent_pcm(self):
        with wave.open(BytesIO(bell_wave())) as audio:
            self.assertEqual((audio.getnchannels(), audio.getsampwidth()), (1, 2))
            self.assertAlmostEqual(audio.getnframes() / audio.getframerate(), 1.4)
            self.assertGreater(len(set(audio.readframes(audio.getnframes()))), 100)

    def test_play_returns_without_waiting_and_does_not_overlap(self):
        entered, release = Event(), Event()
        calls = []

        def play(wav):
            calls.append(wav)
            entered.set()
            release.wait(2)

        bell = DeadlineBell(player=play)
        try:
            bell.play()
            self.assertTrue(entered.wait(1))
            self.assertTrue(bell.busy)
            bell.play()
            self.assertEqual(len(calls), 1)
        finally:
            release.set()
            bell.close()
        self.assertFalse(bell.busy)

    def test_audio_failure_is_reported(self):
        def fail(_wav):
            raise OSError("模拟无音频设备")

        bell = DeadlineBell(player=fail)
        with self.assertLogs("sport_vision.client", level="ERROR"):
            bell.play()
            bell.close()
        self.assertIn("播放失败", bell.error)
