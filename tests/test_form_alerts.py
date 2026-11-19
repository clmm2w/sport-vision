"""带机位的确认告警、公平播报、去重和控制口令优先级。"""

import unittest

from sport_vision.exercises.situp_counter import CountResult
from sport_vision.speech.form_alerts import FormFeedback, LaneFormSpeech, LaneWarning
from sport_vision.speech.situp_speech import TestSpeech
from tests.helpers.alert_voice import AlertVoice


class FormAlertTests(unittest.TestCase):
    def setUp(self):
        self.voice = AlertVoice()
        self.cues = TestSpeech(self.voice)
        self.scheduler = LaneFormSpeech()

    def test_only_confirmed_running_warnings_have_speech(self):
        feedback = FormFeedback()
        unconfirmed = CountResult(0, "手部离开头侧，请恢复", issue="手部离开头侧")
        confirmed = CountResult(0, "手部离开头侧，本次不计", issue="手部离开头侧")
        for result, running in ((unconfirmed, True), (confirmed, False)):
            feedback.observe(result, running=running, captured_at=1)
            self.assertIsNone(feedback.current)
        feedback.observe(confirmed, running=True, captured_at=2)
        self.assertEqual(feedback.current["message"], "未抱头")
        feedback.observe(
            CountResult(0, "手位不清楚", issue="手位不清楚"), running=True, captured_at=3
        )
        self.assertIsNone(feedback.current)
        feedback.observe(
            CountResult(0, "本次不计", issue="臀部明显离垫"), running=True, captured_at=4
        )
        self.assertIsNone(feedback.current)

    def test_same_action_warns_once_and_rearmed_action_can_warn_again(self):
        feedback = FormFeedback()
        bad = CountResult(0, "本次不计", issue="手部离开头侧")
        for at in (0, 2, 4):
            feedback.observe(bad, running=True, captured_at=at)
            current = feedback.current
            self.scheduler.poll(
                [LaneWarning(2, current["episode"], current["message"])], self.cues, at
            )
            self.voice.busy = False
        self.assertEqual(self.voice.spoken, ["3号未抱头"])
        feedback.observe(CountResult(0, "基本计数已就位，请坐起"), running=True, captured_at=5)
        feedback.observe(bad, running=True, captured_at=6)
        self.scheduler.poll([LaneWarning(2, feedback.episode, "未抱头")], self.cues, 6)
        self.assertEqual(self.voice.spoken, ["3号未抱头", "3号未抱头"])

    def test_four_active_lanes_are_fair_and_never_interrupt_each_other(self):
        warnings = [LaneWarning(i, 1, "未抱头") for i in range(4)]
        for index in range(4):
            self.scheduler.poll(warnings, self.cues, index * 2)
            self.scheduler.poll(warnings, self.cues, index * 2 + 0.1)
            self.voice.busy = False
        self.assertEqual(self.voice.spoken, [f"{i}号未抱头" for i in range(1, 5)])
        self.assertEqual(self.voice.stops, 0)

    def test_recovery_discards_unspoken_feedback_instead_of_replaying_it(self):
        self.cues.event("start", "开始")
        self.scheduler.poll([LaneWarning(2, 1, "未抱头")], self.cues, 0)
        self.voice.busy = False
        self.scheduler.poll([], self.cues, 2)
        self.assertEqual(self.voice.spoken, ["开始"])

    def test_control_and_result_cues_have_priority_and_failed_voice_does_not_retry(self):
        self.cues.event("start", "开始")
        self.assertFalse(self.cues.try_form("3号未抱头"))
        self.cues.cancel_form()
        self.assertEqual(self.voice.stops, 0)
        self.voice.busy = False
        self.assertTrue(self.cues.try_form("3号未抱头"))
        self.cues.cancel_form()
        self.assertEqual(self.voice.stops, 1)
        self.cues.event("finish", "本组结束")
        self.assertFalse(self.cues.try_form("2号脚抬起"))
        self.cues.cancel_form()
        self.assertEqual(self.voice.stops, 1)
        self.voice.busy = False
        self.voice.failed = True
        self.assertFalse(TestSpeech(self.voice).try_form("3号未抱头"))
