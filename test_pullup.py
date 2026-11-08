"""Deterministic lifecycle, image geometry, identity and speech regression tests."""

from dataclasses import replace
from pathlib import Path
from io import StringIO
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from pullup_demo import PullUpSpeech, parse_args, run
from pullup_session import Observation, PullUpConfig, PullUpSession
from pullup_vision import BarLine, BarTracker, CameraMotion, PullUpVision, choose_bar, image_lines
from situp_counter import Landmark


READY = Observation(present=True, occupied=True, valid=True, hanging=True, bottom=True)
TOP = replace(READY, hanging=False, bottom=False, top=True)
WAIT = Observation(present=True, occupied=True)
RAISED = replace(WAIT, raised=True)


def pose(shift=0, lift=0, grip=False, hands=0):
    p = [Landmark(0, 0, 0)] * 33
    xy = {0: (200, 180), 11: (150, 220), 12: (250, 220),
          13: (140, 290), 14: (260, 290), 15: (130, 360), 16: (270, 360),
          23: (160, 380), 24: (240, 380), 25: (160, 470), 26: (240, 470),
          27: (160, 560), 28: (240, 560), 29: (155, 560), 30: (245, 560),
          31: (170, 565), 32: (230, 565)}
    if hands or grip:
        xy.update({13: (140, 160), 15: (130, 100)})
    if hands == 2 or grip:
        xy.update({14: (260, 160), 16: (270, 100)})
    for i, (x, y) in xy.items():
        p[i] = Landmark(x + shift, y - lift if i not in (15, 16) or not grip else y, 1)
    return p


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.s = PullUpSession()
        self.time = -0.1

    def feed(self, ob, seconds):
        for _ in range(round(seconds * 10)):
            self.time = round(self.time + 0.1, 6)
            self.s.update(ob, self.time)

    def start(self):
        self.feed(READY, 0.9)
        self.assertEqual(self.s.phase, 'running')
        self.assertEqual(self.s.drain_events(), [('start', '开始测试')])

    def test_single_prompt_and_no_prestart_count(self):
        self.feed(RAISED, 2)
        self.assertEqual(self.s.drain_events(), [('prompt', '请运动员上杠')])
        self.feed(TOP, 1)
        self.assertEqual(self.s.count, 0)
        self.assertNotEqual(self.s.phase, 'running')

    def test_brief_wave_does_not_prompt(self):
        self.feed(RAISED, 0.4)
        self.feed(WAIT, 0.2)
        self.feed(RAISED, 0.4)
        self.assertEqual(self.s.drain_events(), [])

    def test_standing_straight_arms_cannot_start(self):
        self.feed(replace(READY, hanging=False, raised=True), 2)
        self.assertNotEqual(self.s.phase, 'running')

    def test_direct_confirmed_hang_skips_prompt(self):
        self.start()
        self.feed(READY, 1)
        self.assertEqual(self.s.drain_events(), [])

    def test_timeout_requires_lowering_then_new_raise(self):
        self.feed(RAISED, 33)
        self.assertEqual(len(self.s.drain_events()), 1)
        self.feed(RAISED, 2)
        self.assertEqual(self.s.drain_events(), [])
        self.feed(WAIT, 0.1)
        self.feed(RAISED, 0.6)
        self.assertEqual(len(self.s.drain_events()), 1)

    def test_complete_reps_top_hold_half_and_incomplete_extension(self):
        self.start()
        self.feed(replace(TOP, top=False), 0.5)
        self.assertEqual(self.s.count, 0)
        self.feed(TOP, 1)
        self.assertEqual(self.s.count, 1)
        self.feed(replace(TOP, top=False), 0.3)
        self.feed(TOP, 0.3)
        self.assertEqual(self.s.count, 1)
        self.feed(READY, 0.3)
        self.feed(TOP, 0.2)
        self.assertEqual(self.s.count, 2)

    def test_threshold_jitter_cannot_accumulate(self):
        self.start()
        for _ in range(5):
            self.feed(TOP, 0.1)
            self.feed(replace(TOP, top=False), 0.1)
        self.assertEqual(self.s.count, 0)

    def test_occlusion_requires_new_bottom(self):
        self.start()
        self.feed(Observation(issue='Face obscured'), 0.1)
        self.feed(TOP, 0.3)
        self.assertEqual(self.s.count, 0)
        self.assertIn('Face obscured', self.s.reviews)
        self.feed(READY, 0.3)
        self.feed(TOP, 0.2)
        self.assertEqual(self.s.count, 1)

    def test_time_gap_resets_pending_top(self):
        self.start()
        self.feed(TOP, 0.1)
        self.time += 1
        self.s.update(TOP, self.time)
        self.feed(TOP, 0.2)
        self.assertEqual(self.s.count, 0)
        self.assertIn('Frame gap', self.s.reviews)

    def test_bad_timestamps_rejected(self):
        self.s.update(WAIT, 1)
        for now in (1, 0, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                self.s.update(WAIT, now)

    def test_occlusion_and_single_hand_never_end(self):
        self.start()
        self.feed(Observation(issue='Missing wrists', unobservable=True), 2)
        self.feed(replace(WAIT, issue='Single hand released'), 2)
        self.assertEqual(self.s.phase, 'running')

    def test_persistent_occlusion_ends_for_review(self):
        self.start()
        self.feed(Observation(issue='Missing wrists', unobservable=True), 3.1)
        self.assertEqual(self.s.phase, 'finished')
        self.assertEqual(self.s.reason, 'tracking_interrupted')
        self.assertIn('Missing wrists', self.s.reviews)
        self.assertIn('请老师复核', self.s.drain_events()[0][1])

    def test_sustained_slow_feed_ends_for_review(self):
        self.start()
        for _ in range(12):
            self.time += 0.3
            self.s.update(TOP, self.time)
        self.assertEqual(self.s.reason, 'tracking_interrupted')
        self.assertEqual(self.s.count, 0)
        self.assertIn('Frame gap', self.s.reviews)

    def test_release_zero_score_and_frozen_result(self):
        self.start()
        self.feed(replace(WAIT, released=True), 0.9)
        self.assertEqual(self.s.phase, 'finished')
        self.assertEqual(self.s.drain_events(), [('finish', '测试结束，本次完成0个引体向上。')])
        elapsed = self.s.elapsed(self.time)
        self.feed(TOP, 1)
        self.s.finish(self.time)
        self.assertEqual(self.s.count, 0)
        self.assertEqual(self.s.elapsed(self.time), elapsed)
        self.assertEqual(self.s.drain_events(), [])

    def test_release_gap_cannot_finish(self):
        self.start()
        self.feed(replace(WAIT, released=True), 0.5)
        self.time += 1
        self.s.update(replace(WAIT, released=True), self.time)
        self.assertEqual(self.s.phase, 'running')

    def test_manual_end_preserves_score(self):
        self.start()
        self.feed(TOP, 0.2)
        self.s.finish(self.time, 'manual')
        self.assertEqual(self.s.count, 1)
        self.assertIn('已确认1个', self.s.drain_events()[-1][1])

    def test_fatal_tracking_error_preserves_score_and_requires_review(self):
        self.start()
        self.feed(TOP, 0.2)
        self.s.drain_events()
        self.feed(Observation(fatal=True, occupied=True, issue='Multiple people in test area'), 0.1)
        self.feed(READY, 1)
        self.feed(TOP, 1)
        self.assertEqual(self.s.phase, 'finished')
        self.assertEqual(self.s.reason, 'tracking_interrupted')
        self.assertEqual(self.s.count, 1)
        self.assertEqual(self.s.drain_events(), [('finish', '测试结束，已确认1个引体向上。请老师复核。')])

    def test_disconnect_and_truncated_video_need_review(self):
        for reason in ('equipment_interrupted', 'video_truncated'):
            s = PullUpSession()
            s.finish(0, reason)
            self.assertEqual(s.reviews, [reason])
            self.assertEqual(s.drain_events(), [('finish', '测试未开始，未生成成绩。请老师复核。')])

    def test_result_requires_minimum_time_and_empty_area(self):
        self.start()
        self.s.finish(self.time)
        self.s.drain_events()
        self.feed(WAIT, 5.2)
        self.assertEqual(self.s.phase, 'finished')
        self.feed(Observation(), 2.1)
        self.assertEqual(self.s.phase, 'waiting')
        self.assertEqual(self.s.count, 0)

    def test_video_does_not_reset(self):
        self.s.finish(0)
        for n in range(101):
            self.s.update(Observation(), n / 10, auto_reset=False)
        self.assertEqual(self.s.phase, 'finished')

    def test_departure_before_start_releases_attempt(self):
        self.feed(RAISED, 0.6)
        self.s.drain_events()
        generation = self.s.generation
        self.feed(Observation(), 2.1)
        self.assertGreater(self.s.generation, generation)
        self.assertIsNone(self.s.prompt_at)

    def test_ready_confirmation_cannot_bridge_missing_frame(self):
        self.feed(READY, 0.6)
        self.feed(Observation(occupied=True), 0.1)
        self.feed(READY, 0.6)
        self.assertNotEqual(self.s.phase, 'running')


class VisionTests(unittest.TestCase):
    def setUp(self):
        self.cfg = PullUpConfig()
        self.line = BarLine(50, 100, 350, 100)
        self.frame = np.zeros((640, 400, 3), np.uint8)
        self.v = PullUpVision.__new__(PullUpVision)
        self.v.config = self.cfg
        self.v.pose_detector = None
        self.v.reset()

    def observe(self, p, now, running=False, chin=(200, 200)):
        with patch('pullup_vision.detect_poses', return_value=p), patch('pullup_vision.image_lines', return_value=[self.line]), patch.object(self.v, '_face', return_value=chin):
            return self.v.observe(self.frame, round(now*1000), now, running=running)

    def calibrate(self):
        for n in range(6):
            self.observe([pose()], n/10)
        for n in range(6, 16):
            ob = self.observe([pose(grip=True, lift=30)], n/10)
        self.assertTrue(ob.hanging)
        self.assertTrue(ob.valid)

    def test_actual_image_edges_required(self):
        self.assertIsNone(choose_bar([], pose(grip=True), 100))
        self.assertEqual(image_lines(self.frame, 100), [])

    def test_hough_bar_with_tilt_and_scale(self):
        for factor in (0.6, 1, 1.5):
            frame = np.zeros((round(640*factor), round(400*factor), 3), np.uint8)
            cv2.line(frame, (round(40*factor), round(95*factor)), (round(360*factor), round(105*factor)), (255,255,255), max(2, round(3*factor)))
            p = [Landmark(q.x*factor,q.y*factor,q.visibility) for q in pose(grip=True)]
            self.assertIsNotNone(choose_bar(image_lines(frame,100*factor), p,100*factor))

    def test_ambiguous_background_lines_rejected(self):
        self.assertIsNone(choose_bar([self.line, BarLine(40,150,360,150)], pose(grip=True),100))
        self.assertIsNotNone(choose_bar([self.line, BarLine(40,105,360,105)], pose(grip=True),100))

    def test_visible_palms_distinguish_a_gripped_bar_and_prevent_false_release(self):
        self.calibrate()
        athlete = pose(grip=True, lift=70)
        for wrist, pinky, index in ((15, 17, 19), (16, 18, 20)):
            x = athlete[wrist].x
            athlete[wrist] = Landmark(x, 130, 1)
            athlete[pinky] = Landmark(x - 3, 100, 1)
            athlete[index] = Landmark(x + 3, 100, 1)
        self.assertEqual(choose_bar([self.line, BarLine(50, 150, 350, 150)], athlete, 100), self.line)
        observation = self.observe([athlete], 1.6, True, chin=(200, 90))
        self.assertTrue(observation.top)
        self.assertFalse(observation.released)

    def test_short_near_collinear_bar_fragments_bridge_grips(self):
        observed = [BarLine(left, 100, right, 100) for left, right in ((50, 119), (150, 250), (281, 350))]
        bar = choose_bar(observed, pose(grip=True), 100)
        self.assertEqual(bar, self.line)
        self.assertIsNone(choose_bar([BarLine(40, 100, 120, 100), BarLine(270, 100, 360, 100)],
                                    pose(grip=True), 100))

    def test_bar_stability_occlusion_and_motion_latch(self):
        t = BarTracker(self.cfg)
        for n in range(6):
            result = t.update([self.line],pose(grip=True),100,n/10)
        self.assertEqual(result, self.line)
        self.assertEqual(t.update([],pose(grip=True),100,0.8),self.line)
        self.assertIsNone(t.update([BarLine(50,120,350,120)],pose(grip=True),100,1.1))
        self.assertIsNone(t.update([self.line],pose(grip=True),100,1.2))

    def test_single_and_both_raised_hands(self):
        for hands in (1,2):
            self.v.reset()
            ob = self.observe([pose(hands=hands)],0)
            self.assertTrue(ob.raised)
            self.assertFalse(ob.hanging)

    def test_standing_grip_without_lift_never_hanging(self):
        for n in range(10):
            ob = self.observe([pose(grip=True)],n/10)
        self.assertFalse(ob.hanging)

    def test_observed_body_and_feet_lift_confirms_hang(self):
        self.calibrate()
        ob = self.observe([pose(grip=True, lift=30)], 1.6)
        self.assertTrue(ob.hanging)
        self.assertTrue(ob.bottom)
        self.assertFalse(ob.top)
        # Returning to the original support must revoke the readiness evidence.
        ob = self.observe([pose(grip=True)],1.7)
        self.assertFalse(ob.hanging)

    def test_chin_clearance_and_foot_support_gate_actual_top(self):
        self.calibrate()
        athlete = pose(grip=True, lift=70)
        self.assertFalse(self.observe([athlete], 1.6, True, chin=(200, 99)).top)
        self.assertTrue(self.observe([athlete], 1.7, True, chin=(200, 90)).top)
        standing = pose()
        for frame, violation in enumerate(('support', 'occlusion', 'swing'), start=18):
            with self.subTest(violation=violation):
                altered = athlete.copy()
                for i in (27, 28, 29, 30, 31, 32):
                    p = athlete[i]
                    if violation == 'support':
                        altered[i] = standing[i]
                    elif violation == 'occlusion':
                        altered[i] = Landmark(p.x, p.y, 0)
                    else:
                        altered[i] = Landmark(p.x + 90, p.y, 1)
                ob = self.observe([altered], frame / 10, True, chin=(200, 90))
                self.assertFalse(ob.valid)
                self.assertFalse(ob.top)
                self.assertTrue(ob.issue)

    def test_two_people_and_identity_jump_are_not_scored(self):
        self.observe([pose()],0)
        ob = self.observe([pose(),pose(shift=100)],0.1,True)
        self.assertFalse(ob.valid)
        self.assertTrue(ob.fatal)
        ob = self.observe([pose(shift=200)],0.2,True)
        self.assertIn('identity',ob.issue)
        self.assertFalse(ob.valid)

    def test_locked_bar_ignores_bystanders_outside_lane(self):
        self.calibrate()
        ob = self.observe([pose(shift=300), pose(grip=True, lift=70)], 1.6, True, chin=(200, 90))
        self.assertTrue(ob.top)
        partial = [Landmark(0, 0, 0)] * 33
        partial[15] = Landmark(275, 180, 1)
        ob = self.observe([partial, pose(grip=True, lift=70)], 1.7, True, chin=(200, 90))
        self.assertTrue(ob.occupied)
        self.assertTrue(ob.fatal)
        self.assertFalse(ob.top)

    def test_long_loss_and_bar_failure_require_review(self):
        self.calibrate()
        self.assertFalse(self.observe([], 1.6, True).fatal)
        self.assertTrue(self.observe([], 2.6, True).fatal)
        self.v.reset()
        self.calibrate()
        self.v.bar.failed = True
        ob = self.observe([pose(grip=True, lift=30)], 1.6, True)
        self.assertTrue(ob.fatal)
        self.assertFalse(ob.released)

    def test_missing_wrists_cannot_release(self):
        for n in range(6):
            self.observe([pose(grip=True)],n/10)
        p = pose()
        p[15] = Landmark(100,400,0)
        ob = self.observe([p],0.6,True)
        self.assertFalse(ob.released)

    def test_both_wrists_release_but_one_does_not(self):
        for n in range(6):
            self.observe([pose(grip=True)],n/10)
        self.assertFalse(self.observe([pose(hands=1)],0.6,True).released)
        self.assertTrue(self.observe([pose()],0.7,True).released)

    def test_background_camera_translation_detected(self):
        rng = np.random.default_rng(14)
        frame = rng.integers(0,256,(640,640,3),dtype=np.uint8)
        motion = CameraMotion()
        self.assertFalse(motion.moved(frame,pose(),100))
        self.assertFalse(motion.moved(frame,pose(),100))
        translated = cv2.warpAffine(frame,np.float32([[1,0,20],[0,1,0]]),(640,640))
        self.assertTrue(motion.moved(translated,pose(),100))

    def test_face_must_match_athlete_and_be_large_enough(self):
        def face(x, width=0.15):
            pts = [SimpleNamespace(x=x,y=180/640) for _ in range(478)]
            pts[234] = SimpleNamespace(x=x-width/2,y=0.3)
            pts[454] = SimpleNamespace(x=x+width/2,y=0.3)
            pts[152] = SimpleNamespace(x=x,y=0.34)
            return pts
        for faces, expected in (([face(0.5)],True),([face(0.9)],False),
                                ([face(0.5,0.02)],False),([face(0.5),face(0.5)],False),([],False)):
            self.v.face_detector = SimpleNamespace(detect_for_video=lambda *args: SimpleNamespace(face_landmarks=faces))
            result = self.v._face(self.frame,pose(),1,100)
            self.assertEqual(result is not None,expected)


class SpeechTests(unittest.TestCase):
    def test_start_protected_counts_coalesced_and_final_replaces(self):
        calls = []
        backend = SimpleNamespace(busy=True, play=calls.append)
        speech = PullUpSpeech(backend)
        speech.event('start','开始测试')
        speech.event('count','1')
        speech.event('count','2')
        speech.poll()
        self.assertEqual(calls,['开始测试'])
        backend.busy = False
        speech.poll()
        self.assertEqual(calls,['开始测试','2'])
        speech.event('count','3')
        speech.event('finish','测试结束')
        speech.poll()
        speech.event('count','4')
        speech.poll()
        self.assertEqual(calls,['开始测试','2','测试结束'])


class RunnerTests(unittest.TestCase):
    def test_cli_rejects_invalid_modes_and_overwrite(self):
        with TemporaryDirectory() as directory:
            model = Path(directory) / 'model.task'
            model.touch()
            output = Path(directory) / 'existing.mp4'
            output.write_bytes(b'keep')
            common = ['--model',str(model),'--face-model',str(model)]
            for invalid in ([], ['--camera','--no-preview'], ['--camera','-1'],
                            ['--camera','--output',str(output)], [str(output),'--record'],
                            [str(output),'--output',str(output)]):
                with self.subTest(invalid=invalid), patch('sys.stderr',new=StringIO()), self.assertRaises(SystemExit):
                    parse_args(common + invalid)
            self.assertEqual(output.read_bytes(),b'keep')
            self.assertEqual(parse_args(common + ['--camera']).camera,0)

    def test_complete_video_counts_once_and_stops_at_release(self):
        with TemporaryDirectory() as directory:
            source = Path(directory)/'source.mp4'
            writer = cv2.VideoWriter(str(source),cv2.VideoWriter_fourcc(*'mp4v'),10,(400,640))
            for _ in range(50):
                writer.write(np.zeros((640,400,3),np.uint8))
            writer.release()
            sequence = [READY]*9 + [TOP]*3 + [replace(WAIT,released=True)]*9 + [TOP]*29
            def observe(*args,**kwargs):
                return sequence.pop(0)
            fake = SimpleNamespace(bar=SimpleNamespace(line=None),chin=None,landmarks=None,observe=observe)
            args = SimpleNamespace(camera=None,record=False,model=Path('pose'),face_model=Path('face'),silent=True,
                                   video=source,output=None,preview=False)
            with patch('pullup_demo.PullUpVision') as constructor, patch('builtins.print') as printed:
                constructor.return_value.__enter__.return_value = fake
                run(args)
            logs = '\n'.join(str(c) for c in printed.call_args_list)
            self.assertIn('本次完成1个引体向上',logs)
            self.assertEqual(len(sequence),29)
            self.assertNotIn('video_truncated',logs)

    def test_video_pipeline_exports_and_reports_truncation(self):
        with TemporaryDirectory() as directory:
            source = Path(directory)/'source.mp4'
            output = Path(directory)/'result.mp4'
            writer = cv2.VideoWriter(str(source),cv2.VideoWriter_fourcc(*'mp4v'),10,(400,640))
            for _ in range(15):
                writer.write(np.zeros((640,400,3),np.uint8))
            writer.release()
            fake = SimpleNamespace(bar=SimpleNamespace(line=None), chin=None, landmarks=None,
                                   observe=lambda *a,**k: READY)
            args = SimpleNamespace(camera=None,record=False,model=Path('pose'),face_model=Path('face'),silent=True,
                                   video=source,output=output,preview=False)
            with patch('pullup_demo.PullUpVision') as constructor, patch('builtins.print') as printed:
                constructor.return_value.__enter__.return_value = fake
                run(args)
            self.assertTrue(output.is_file())
            capture = cv2.VideoCapture(str(output))
            self.assertEqual(capture.get(cv2.CAP_PROP_FRAME_COUNT),15)
            capture.release()
            self.assertTrue(any('video_truncated' in str(c) for c in printed.call_args_list))


if __name__ == '__main__':
    unittest.main()
