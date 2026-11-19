"""Complete countdowns and result messages survive interruptions and quick restarts."""

import unittest

from sport_vision.speech.situp_speech import TestSpeech, situp_result_announcement
from sport_vision.exercises.situp_basic import BasicMotionCounter
from sport_vision.exercises.situp_counter import CountResult
from tests.helpers.poses import pose
from tests.helpers.poses import core


class SpeechBackend:
    def __init__(self):
        self.busy = False
        self.spoken = []
        self.waits = 0

    def play(self, text):
        self.spoken.append(text)
        self.busy = True

    def wait(self, timeout):
        self.waits += 1
        self.busy = False


class CompleteSpeechTests(unittest.TestCase):
    def setUp(self):
        self.backend = SpeechBackend()
        self.cues = TestSpeech(self.backend)

    def complete(self):
        self.backend.busy = False
        self.cues.poll()

    def test_missed_countdown_ticks_are_recovered_before_the_start_cue(self):
        for remaining in (5, 4, 2, 0):
            self.cues.event("countdown", str(remaining))
        self.cues.event("start", "开始")
        self.cues.event("count", "1")
        self.cues.event("count", "2")
        self.assertEqual(self.backend.spoken, ["5"])
        for _ in range(5):
            self.complete()
        self.assertEqual(self.backend.spoken, ["5", "4", "3", "2", "1", "开始"])
        self.assertFalse(self.cues.countdown_pending)
        self.complete()
        self.assertEqual(self.backend.spoken[-1], "2")

    def test_result_interrupts_countdown_but_next_round_cannot_cut_it_off(self):
        self.cues.event("countdown", "5")
        self.cues.event("countdown", "3")
        result = "测试未开始，无成绩。请重新测试。"
        self.cues.event("finish", result)
        self.cues.event("prompt", "下一位准备")
        self.assertEqual(self.backend.spoken, ["5", result])
        self.assertTrue(self.cues.result_pending)
        self.complete()
        self.assertEqual(self.backend.spoken, ["5", result, "下一位准备"])

    def test_exit_drains_two_protected_results_completely(self):
        self.cues.event("finish", "第一轮测试完成，共十个。")
        self.cues.event("finish", "第二轮未开测，无成绩。")
        self.cues.wait()
        self.assertEqual(
            self.backend.spoken, ["第一轮测试完成，共十个。", "第二轮未开测，无成绩。"]
        )
        self.assertEqual(self.backend.waits, 2)
        self.assertFalse(self.backend.busy)

    def test_ready_instruction_must_finish_before_scoring_can_start(self):
        self.cues.event("prompt", "请在垫子上躺稳。")
        self.assertTrue(self.cues.preparation_pending)
        self.assertFalse(self.cues.countdown_pending)
        self.complete()
        self.assertFalse(self.cues.preparation_pending)

    def test_cancelled_preparation_clears_countdown_and_start_before_saving(self):
        from tests.helpers.alert_voice import AlertVoice

        voice = AlertVoice()
        cues = TestSpeech(voice)
        cues.event("countdown", "5")
        cues.event("countdown", "2")
        cues.event("start", "开始")
        cues.cancel_preparation()
        self.assertEqual(voice.stops, 1)
        self.assertFalse(cues.preparation_pending)
        cues.poll()
        self.assertEqual(voice.spoken, ["5"])
        cues.event("finish", "本组未开测，无成绩。")
        self.assertEqual(voice.spoken[-1], "本组未开测，无成绩。")

    def test_each_outcome_announces_the_score_and_what_happens_next(self):
        expected = {
            "completed": "本次完成3个",
            "review": "复核",
            "retake": "重新测试",
            "equipment_interrupted": "设备中断",
            "early_stop": "提前结束",
            "storage_error": "保存失败",
        }
        for status, phrase in expected.items():
            with self.subTest(status=status):
                message = situp_result_announcement(3, True, status)
                self.assertIn(phrase, message)
                self.assertIn("3个仰卧起坐", message)

    def test_cancelled_preparation_is_not_reported_as_a_zero_score(self):
        self.assertIn("本次完成0个", situp_result_announcement(0, True, "completed"))
        for status in ("not_ready", "early_stop", "equipment_interrupted", "storage_error"):
            with self.subTest(status=status):
                message = situp_result_announcement(0, False, status)
                self.assertIn("测试未开始，无成绩", message)
                self.assertNotIn("0个", message)

    def test_confirmed_violation_speaks_once_and_next_cycle_can_warn_again(self):
        counter = BasicMotionCounter()
        counter.arm_confirmed_down(pose())
        bad = pose(up=True, wrist=(180, 80, 1))
        self.cues.observe_form(counter.update(bad, 0), running=True)
        self.assertEqual(self.backend.spoken, [])
        for t in (100, 200, 300):
            self.cues.observe_form(counter.update(bad, t), running=True)
            self.complete()
        self.assertEqual(self.backend.spoken, ["未抱头"])
        for t, frame in (
            (400, None),
            (500, pose(up=True)),
            (600, pose()),
            (700, pose()),
            (800, pose()),
            (900, bad),
            (1000, bad),
            (1080, bad),
        ):
            self.cues.observe_form(counter.update(frame, t), running=True)
            self.complete()
        self.assertEqual(self.backend.spoken, ["未抱头"] * 2)
        self.assertEqual(counter.count, 0)

    def test_disabled_hip_lift_rule_does_not_generate_correction_speech(self):
        from sport_vision.exercises.situp_counter import Landmark

        counter = BasicMotionCounter()
        counter.arm_confirmed_down(core())
        raised = core(up=True)
        raised[23] = Landmark(110, 130, 1)
        for time in (0, 100, 200):
            self.cues.observe_form(counter.update(raised, time), running=True)
            self.complete()
        self.cues.observe_form(counter.update(core(), 300), running=True)
        self.assertEqual(self.backend.spoken, [])
        self.assertEqual(counter.count, 1)

    def test_busy_corrections_are_dropped_and_never_replayed(self):
        self.cues.event("start", "开始")
        self.cues.event("form", "脚抬起")
        self.assertEqual(self.backend.spoken, ["开始"])
        self.complete()
        self.assertEqual(self.backend.spoken, ["开始"])
        self.cues.event("count", "1")
        self.cues.event("form", "未抱头")
        self.cues.poll()
        self.cues.event("form", "臀离垫")
        self.complete()
        self.assertEqual(self.backend.spoken, ["开始", "1"])
        self.cues.event("finish", "测试完成")
        self.complete()
        self.assertEqual(self.backend.spoken[-1], "测试完成")
        self.cues.event("form", "过期提醒")
        self.complete()
        self.assertNotIn("过期提醒", self.backend.spoken)

    def test_count_and_finish_interrupt_correction_immediately(self):
        self.cues.event("form", "未抱头")
        self.assertTrue(self.backend.busy)
        self.cues.event("count", "2")
        self.assertEqual(self.backend.spoken, ["未抱头", "2"])
        self.complete()
        self.cues.event("form", "臀离垫")
        self.cues.event("finish", "测试完成")
        self.assertEqual(self.backend.spoken[-2:], ["臀离垫", "测试完成"])
        self.complete()
        self.assertEqual(self.backend.spoken.count("2"), 1)

    def test_incomplete_motion_feedback_reaches_speech_once(self):
        counter = BasicMotionCounter(motion_standards=True)
        counter.arm_confirmed_down(core())
        frames = (
            [core(angle=30)] * 2
            + [core()] * 4
            + [core(up=True)] * 2
            + [core(angle=25)] * 2
            + [core(up=True)] * 4
        )
        for i, frame in enumerate(frames):
            result = counter.update(frame, i * 100)
            # The preview can take many snapshots of the same inference result.
            for _ in range(3):
                self.cues.observe_form(result, running=True)
                self.complete()
        self.assertEqual(self.backend.spoken, ["未坐起", "未躺平"])
        self.assertEqual(counter.count, 1)

    def test_only_running_confirmed_rejections_are_announced(self):
        messages = {
            "手部离开头侧": "未抱头",
            "脚部明显抬起": "脚抬起",
            "臀部明显离垫": "臀离垫",
            "未躺平": "未躺平",
            "未坐起": "未坐起",
        }
        for issue, message in messages.items():
            with self.subTest(issue=issue):
                backend = SpeechBackend()
                cues = TestSpeech(backend)
                rejected = CountResult(0, "本次不计；请恢复姿势并重新躺稳", issue=issue)
                cues.observe_form(rejected, running=False)
                cues.observe_form(
                    CountResult(0, "关键点短暂丢失，暂停计数", issue=issue), running=True
                )
                self.assertEqual(backend.spoken, [])
                cues.observe_form(rejected, running=True)
                self.assertEqual(len(backend.spoken), 1)
                self.assertEqual(backend.spoken[0], message)

    def test_removed_slide_rule_has_no_voice_cue(self):
        self.cues.observe_form(
            CountResult(0, "本次不计", issue="髋部明显滑移或翻滚借力"), running=True
        )
        self.assertEqual(self.backend.spoken, [])


if __name__ == "__main__":
    unittest.main()
