"""头顶手位容差应接受抱头，仍拒绝松手、撑垫和前伸。"""

import unittest

from sport_vision.exercises.situp_basic import BasicMotionCounter
from sport_vision.exercises.situp_counter import Landmark
from tests.helpers.poses import core, transform


class HeadTopHandTests(unittest.TestCase):
    @staticmethod
    def hand_pose(angle=0, *, dx=0.34, dy=-0.15, visibility=1):
        points = core(angle=angle)
        ear = points[7]
        points[15] = Landmark(ear.x + 60 * dx, ear.y + 60 * dy, visibility)
        return points

    @staticmethod
    def boundary_pose(dx, dy):
        points = core()
        # 整数肩髋长度让临界值不受三角函数舍入影响。
        points[11] = Landmark(10, 150, 1)
        ear = points[7]
        points[15] = Landmark(ear.x + 100 * dx, ear.y + 100 * dy, 1)
        return points

    def test_head_top_hand_completes_cycle_without_review_at_any_scale_or_direction(self):
        for scale in (0.75, 1, 2):
            for mirror in (False, True):
                with self.subTest(scale=scale, mirror=mirror):
                    counter = BasicMotionCounter(motion_standards=False)
                    for index, angle in enumerate((0, 20, 60, 20, 0)):
                        frame = transform(self.hand_pose(angle), scale=scale, mirror=mirror)
                        result = counter.update(frame, index * 100)
                        self.assertEqual(result.issue, "")
                        self.assertFalse(counter._form_blocked)
                        self.assertEqual(result.count, int(index == 4))

    def test_sustained_loose_support_forward_and_raised_hands_still_block(self):
        cases = {
            "松手下垂": (0.1, 0.34),
            "撑垫": (0.25, 0.85),
            "前伸": (0.8, 0.05),
            "离头上举": (0.1, -0.36),
        }
        for label, (dx, dy) in cases.items():
            for scale, mirror in ((0.75, False), (1, True), (2, False)):
                with self.subTest(action=label, scale=scale, mirror=mirror):
                    counter = BasicMotionCounter(motion_standards=False)
                    counter.update(transform(self.hand_pose(), scale=scale, mirror=mirror), 0)
                    bad = transform(self.hand_pose(60, dx=dx, dy=dy), scale=scale, mirror=mirror)
                    for timestamp in (100, 279):
                        self.assertEqual(counter.update(bad, timestamp).count, 0)
                        self.assertFalse(counter._form_blocked)
                    result = counter.update(bad, 280)
                    self.assertEqual(counter._form_blocked, "手部离开头侧")
                    self.assertIn("本次不计", result.phase)
                    self.assertEqual(result.count, 0)
                    recovered = transform(self.hand_pose(60), scale=scale, mirror=mirror)
                    self.assertEqual(counter.update(recovered, 350).count, 0)

    def test_head_top_hand_cannot_hide_the_other_clear_hand_away(self):
        for good_side in (0, 1):
            with self.subTest(good_side=good_side):
                counter = BasicMotionCounter(motion_standards=False)
                counter.update(self.hand_pose(), 0)
                frame = self.hand_pose(60)
                good = frame[15]
                ear = frame[7]
                frame[15 + good_side] = good
                frame[16 - good_side] = Landmark(ear.x + 60 * 0.8, ear.y, 1)
                self.assertEqual(counter._form_status(frame), ("手部离开头侧", False))
                counter.update(frame, 100)
                counter.update(frame, 280)
                self.assertEqual(counter._form_blocked, "手部离开头侧")
                self.assertEqual(counter.count, 0)

    def test_occluded_or_uncertain_points_remain_unknown(self):
        no_head = self.hand_pose()
        no_head[7] = Landmark(no_head[7].x, no_head[7].y, 0.59)
        frames = (
            self.hand_pose(visibility=0.49),
            no_head,
            self.hand_pose(dx=0.8, visibility=0.79),
        )
        for frame in frames:
            with self.subTest(frame=frame):
                counter = BasicMotionCounter(motion_standards=False)
                self.assertEqual(counter._form_status(frame), ("手位不清楚，暂停确认动作", True))
                for timestamp in (0, 180, 360):
                    result = counter.update(frame, timestamp)
                    self.assertEqual(result.issue, "手位不清楚，请复核")
                    self.assertFalse(counter._form_blocked)

    def test_head_top_band_boundaries_keep_downward_and_forward_limits(self):
        cases = (
            (0.32, -0.24, True),  # 半径恰为0.40。
            (0.3201, -0.24, False),
            (0.24, -0.30, True),  # 向上容差恰为0.30。
            (0.24, -0.3001, False),
            (0.35, -0.15, True),  # 横向仍限于0.35。
            (0.3501, -0.15, False),
            (0.35, -0.01, True),
            (0.35, 0.01, False),  # 额外容差不延伸至头下方。
            (0, 0.20, True),  # 原有下移上限保持不变。
            (0, 0.2001, False),
            (0.30, 0, True),  # 原有耳侧区域保持不变。
        )
        for dx, dy, accepted in cases:
            with self.subTest(dx=dx, dy=dy):
                counter = BasicMotionCounter(motion_standards=False)
                expected = ("", False) if accepted else ("手部离开头侧", False)
                self.assertEqual(counter._form_status(self.boundary_pose(dx, dy)), expected)


class ReturnHandJumpTests(unittest.TestCase):
    @staticmethod
    def frame(angle, *, side=0, wrist_drop=0, elbow_drop=0):
        points = core(angle=angle)
        ear = points[7]
        points[0] = Landmark(ear.x - 5, ear.y, 1)
        for index in (0, 1):
            wrist_y = ear.y + (wrist_drop if index == side else 0)
            elbow_y = ear.y + 18 + (elbow_drop if index == side else 0)
            points[15 + index] = Landmark(ear.x + 4, wrist_y, 1)
            points[13 + index] = Landmark(ear.x + 15, elbow_y, 1)
        return points

    def approaching_return(self, counter, *, mirror=False):
        for timestamp, angle in ((0, 0), (200, 60), (400, 35)):
            counter.update(transform(self.frame(angle), mirror=mirror), timestamp)

    def test_return_waits_for_jump_to_clear_then_counts_once_with_review(self):
        for side, mirror in ((0, False), (1, True)):
            with self.subTest(side=side, mirror=mirror):
                counter = BasicMotionCounter(motion_standards=False)
                self.approaching_return(counter, mirror=mirror)
                for timestamp, angle in ((420, 25), (540, 12), (620, 5)):
                    frame = self.frame(angle, side=side, wrist_drop=48, elbow_drop=24)
                    result = counter.update(transform(frame, mirror=mirror), timestamp)
                    self.assertEqual(result.count, 0)
                    self.assertEqual(result.issue, "手位不清楚，请复核")
                frame = transform(self.frame(3), mirror=mirror)
                result = counter.update(frame, 640)
                self.assertEqual(result.count, 1)
                self.assertEqual(result.issue, "手位不清楚，请复核")
                self.assertEqual(counter.update(frame, 800).count, 1)

    def test_sustained_support_still_blocks_after_jump_wait(self):
        counter = BasicMotionCounter(motion_standards=False)
        self.approaching_return(counter)
        frame = self.frame(5, wrist_drop=48, elbow_drop=24)
        for timestamp in (420, 620, 769):
            self.assertEqual(counter.update(frame, timestamp).count, 0)
        result = counter.update(frame, 770)
        self.assertEqual(result.count, 0)
        self.assertIn("本次不计", result.phase)

    def test_wrist_moving_alone_still_uses_normal_confirmation_time(self):
        counter = BasicMotionCounter(motion_standards=False)
        self.approaching_return(counter)
        frame = self.frame(5, wrist_drop=48)
        self.assertEqual(counter.update(frame, 420).count, 0)
        result = counter.update(frame, 600)
        self.assertEqual(result.count, 0)
        self.assertIn("本次不计", result.phase)

    def test_return_jump_cannot_hide_clear_foot_lift(self):
        counter = BasicMotionCounter(motion_standards=False)
        self.approaching_return(counter)
        frame = self.frame(5, wrist_drop=48, elbow_drop=24)
        self.assertEqual(counter.update(frame, 420).count, 0)
        frame[27] = Landmark(180, 115, 1)
        counter.update(frame, 440)
        result = counter.update(frame, 540)
        self.assertEqual(result.count, 0)
        self.assertIn("脚部明显抬起", result.phase)

    def test_occluded_wrist_does_not_accumulate_clear_violation_time(self):
        counter = BasicMotionCounter(motion_standards=False)
        self.approaching_return(counter)
        frame = self.frame(5, wrist_drop=48, elbow_drop=24)
        counter.update(frame, 420)
        hidden = frame.copy()
        hidden[15] = Landmark(0, 0, 0)
        for timestamp in (440, 610, 750):
            self.assertEqual(counter.update(hidden, timestamp).count, 0)
        result = counter.update(frame, 770)
        self.assertEqual(result.count, 0)
        self.assertNotIn("本次不计", result.phase)
        self.assertEqual(counter.update(self.frame(3), 790).count, 0)

    def test_headward_low_jump_waits_for_same_hand_when_other_hand_is_hidden(self):
        for recovers in (True, False):
            with self.subTest(recovers=recovers):
                counter = BasicMotionCounter(motion_standards=False)
                self.approaching_return(counter)
                frame = self.frame(5)
                nose = frame[0]
                frame[13] = Landmark(nose.x - 18, nose.y + 36, 1)
                frame[15] = Landmark(nose.x - 32, nose.y + 48, 1)
                frame[16] = Landmark(0, 0, 0)
                for timestamp in (420, 620, 780):
                    result = counter.update(frame, timestamp)
                    self.assertEqual(result.count, 0)
                    self.assertEqual(result.issue, "手位不清楚，请复核")
                if recovers:
                    result = counter.update(self.frame(3), 820)
                    self.assertEqual(result.count, 1)
                    self.assertEqual(result.issue, "手位不清楚，请复核")
                else:
                    counter.update(frame, 920)
                    result = counter.update(frame, 1100)
                    self.assertEqual(result.count, 0)
                    self.assertIn("本次不计", result.phase)

    def test_near_ear_occlusion_remembers_return_while_waiting_for_hand(self):
        for mirror in (False, True):
            with self.subTest(mirror=mirror):
                counter = BasicMotionCounter(motion_standards=False)
                self.approaching_return(counter, mirror=mirror)
                for timestamp, angle in ((420, 18), (460, 5)):
                    hidden = self.frame(angle, wrist_drop=18)
                    hidden[16] = Landmark(0, 0, 0)
                    result = counter.update(transform(hidden, mirror=mirror), timestamp)
                    self.assertEqual(result.count, 0)
                    self.assertEqual(result.issue, "手位不清楚，请复核")
                result = counter.update(transform(self.frame(15), mirror=mirror), 540)
                self.assertEqual(result.count, 1)
                self.assertEqual(result.issue, "手位不清楚，请复核")
                counter.update(transform(self.frame(60), mirror=mirror), 690)
                self.assertEqual(
                    counter.update(transform(self.frame(0), mirror=mirror), 910).count, 2
                )

    def test_sustained_release_at_low_rejects_only_current_cycle(self):
        counter = BasicMotionCounter(motion_standards=False)
        self.approaching_return(counter)
        away = self.frame(0, wrist_drop=18)
        away[16] = Landmark(0, 0, 0)
        for timestamp in (420, 550, 700):
            self.assertEqual(counter.update(away, timestamp).count, 0)
        rejected = counter.update(away, 770)
        self.assertEqual(rejected.count, 0)
        self.assertIn("本次不计", rejected.phase)
        # 下一次只有一帧手位清楚的低位，随后立即起身。
        self.assertEqual(counter.update(self.frame(0), 800).count, 0)
        counter.update(self.frame(60), 840)
        self.assertEqual(counter.update(self.frame(0), 1110).count, 1)

    def test_hand_recovery_without_reaching_low_cannot_complete_cycle(self):
        counter = BasicMotionCounter(motion_standards=False)
        self.approaching_return(counter)
        hidden = self.frame(23, wrist_drop=18)
        hidden[16] = Landmark(0, 0, 0)
        self.assertEqual(counter.update(hidden, 420).count, 0)
        self.assertEqual(counter.update(self.frame(23), 480).count, 0)
        self.assertEqual(counter.update(self.frame(60), 550).count, 0)

    def test_crossed_hands_at_back_of_head_with_wrist_hidden_on_return(self):
        def crossed(angle, *, occluded=False):
            points = self.frame(angle)
            ear = points[7]
            points[15] = Landmark(ear.x + 9, ear.y + (18 if occluded else 0), 1)
            points[16] = Landmark(ear.x + 10, ear.y - 3, 0 if occluded else 1)
            return points

        counter = BasicMotionCounter(motion_standards=False)
        for timestamp, angle in ((0, 0), (200, 60), (400, 35)):
            self.assertEqual(counter.update(crossed(angle), timestamp).count, 0)
        result = counter.update(crossed(5, occluded=True), 420)
        self.assertEqual(result.count, 0)
        self.assertEqual(result.issue, "手位不清楚，请复核")
        self.assertEqual(counter.update(crossed(0), 520).count, 1)

    def test_clear_release_during_occlusion_wait_still_rejects(self):
        counter = BasicMotionCounter(motion_standards=False)
        self.approaching_return(counter)
        self.assertEqual(counter.update(self.frame(5, wrist_drop=18), 420).count, 0)
        released = self.frame(0, wrist_drop=48)
        for timestamp in (460, 550):
            self.assertEqual(counter.update(released, timestamp).count, 0)
        self.assertIn("本次不计", counter.update(released, 640).phase)
        self.assertEqual(counter.update(self.frame(0), 660).count, 0)


if __name__ == "__main__":
    unittest.main()
