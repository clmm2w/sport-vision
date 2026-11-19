"""显卡边界的坐标、单人约束、失跟恢复和 CPU 回退，不依赖显卡或联网。"""

from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from sport_vision.exercises.situp_counter import Landmark
from sport_vision.exercises.tracking import (
    duplicate_pose,
    overlaps_tracked_body,
    pose_repeats_leg_detection,
)
from sport_vision.vision.gpu_device import preferred_adapter
from sport_vision.vision.pullup_vision import BarLine, PullUpVision
from sport_vision.vision.single_pose import (
    SITUP_POSE_LIMIT,
    DirectMLPose,
    SinglePoseDetector,
    anchors,
    detection_input,
    original_landmarks,
    pose_transform,
)


class SinglePoseTests(unittest.TestCase):
    def test_adapter_selection_prefers_dedicated_memory(self):
        integrated = dict(id=0, name="核显", memory=128, vendor=0x8086)
        dedicated = dict(id=1, name="独显", memory=4096, vendor=0x10DE)
        self.assertEqual(preferred_adapter([integrated, dedicated]), dedicated)
        with self.assertRaises(RuntimeError):
            preferred_adapter([])

    def test_detector_anchors_and_letterbox_keep_pixel_coordinates(self):
        self.assertEqual(anchors().shape, (2254, 2))
        self.assertTrue(np.all(anchors() >= 0))
        frame = np.zeros((1080, 1920, 3), np.uint8)
        tensor, scale, offset = detection_input(frame)
        self.assertEqual(tensor.shape, (1, 3, 224, 224))
        self.assertAlmostEqual((112 - offset[0]) / scale, 960)
        self.assertAlmostEqual((112 - offset[1]) / scale, 540)
        self.assertEqual(tensor.dtype, np.float32)

    def test_affine_round_trip_including_horizontal_athlete(self):
        for center, top in (
            ([640, 360], [640, 100]),
            ([640, 360], [900, 360]),
            ([200, 400], [40, 240]),
        ):
            matrix = pose_transform(
                np.array(center, dtype=float), np.array(top, dtype=float), (720, 1280)
            )
            originals = np.c_[np.linspace(100, 800, 39), np.linspace(150, 600, 39)]
            projected = np.c_[originals, np.ones(39)] @ matrix.T
            raw = np.zeros((39, 5), dtype=np.float32)
            raw[:, :2] = projected
            restored, probabilities = original_landmarks(raw, matrix)
            np.testing.assert_allclose(restored, originals, atol=0.0001)
            np.testing.assert_allclose(probabilities, 0.5)

    def test_degenerate_and_nonfinite_roi_is_rejected(self):
        for top in ([0, 0], [float("nan"), 10], [1e9, 0]):
            self.assertIsNone(pose_transform(np.zeros(2), np.array(top), (100, 200)))

    def test_roi_keeps_training_margin_around_auxiliary_body_circle(self):
        matrix = pose_transform(np.array([100.0, 100.0]), np.array([100.0, 0.0]), (300, 400))
        center = matrix @ np.array([100.0, 100.0, 1.0])
        top = matrix @ np.array([100.0, 0.0, 1.0])
        np.testing.assert_allclose(center, [128, 128])
        np.testing.assert_allclose(top, [128, 25.6])

    def model(self, *, score=0.9):
        model = object.__new__(DirectMLPose)
        raw = np.zeros((1, 195), dtype=np.float32)
        points = raw.reshape(39, 5)
        points[:, :2] = [128, 128]
        points[:, 3:] = 2
        points[34, :2] = [128, 30]
        model.landmarker = SimpleNamespace(
            run=Mock(return_value=(raw, np.array([[score]], np.float32)))
        )
        model.landmark_output, model.confidence_output, model.landmarker_input = (
            "pose",
            "score",
            "input",
        )
        model.reset_tracking()
        model._detect = Mock(return_value=(np.array([640.0, 360.0]), np.array([640.0, 120.0])))
        return model

    def test_one_person_33_points_and_tracking_avoids_repeated_detection(self):
        model = self.model()
        frame = np.zeros((720, 1280, 3), np.uint8)
        result = model.detect(frame, 100)
        self.assertEqual(len(result), 1)
        self.assertEqual(len(result[0]), 33)
        self.assertAlmostEqual(result[0][0].x, 640)
        self.assertAlmostEqual(result[0][0].y, 360)
        model.detect(frame, 120)
        self.assertEqual(model._detect.call_count, 1)
        model.detect(frame, 1000)
        self.assertEqual(model._detect.call_count, 2)

    def test_low_confidence_or_invalid_confidence_discards_tracking(self):
        for score in (0.1, float("nan")):
            model = self.model(score=score)
            self.assertEqual(model.detect(np.zeros((720, 1280, 3), np.uint8), 0), [])
            self.assertIsNone(model._roi)

    def test_horizontal_acquisition_can_recover_reversed_legs(self):
        model = self.model()
        center, top = np.array([200.0, 200.0]), np.array([80.0, 192.0])
        model._detect.return_value = center, top
        reversed_pose, recovered = ([Landmark(0, 0, 0)] * 33 for _ in range(2))
        for index, wrong, correct in (
            (11, (90, 190), (290, 190)),
            (23, (190, 200), (190, 200)),
            (25, (240, 220), (130, 150)),
            (27, (260, 180), (90, 210)),
        ):
            reversed_pose[index] = Landmark(*wrong, 1)
            recovered[index] = Landmark(*correct, 1)
        corrected_roi = center, 2 * center - top
        model._landmarks = Mock(
            side_effect=[
                (reversed_pose, (center, top)),
                (recovered, corrected_roi),
                (recovered, corrected_roi),
            ]
        )
        frame = np.zeros((400, 400, 3), np.uint8)
        self.assertEqual(model.detect(frame, 0), [recovered])
        np.testing.assert_array_equal(model._landmarks.call_args.args[2], corrected_roi[1])
        self.assertEqual(model.detect(frame, 20), [recovered])
        self.assertEqual(model._detect.call_count, 1)
        self.assertEqual(model._landmarks.call_count, 3)

    def test_candidate_detection_removes_duplicate_anchors_but_keeps_other_people(self):
        model = self.model()
        model._anchors = np.zeros((3, 2), dtype=np.float32)
        boxes = np.zeros((3, 12), dtype=np.float32)
        boxes[:, :8] = [
            [40, 50, 20, 25, 40, 100, 40, 20],
            [41, 51, 20, 25, 41, 101, 41, 21],
            [110, 60, 20, 25, 110, 110, 110, 20],
        ]
        model.detector_input = "input"
        model.detector = SimpleNamespace(
            run=Mock(return_value=(boxes[None], np.array([[[3], [2], [1]]], np.float32)))
        )
        frame = np.zeros((224, 224, 3), np.uint8)
        poses = model.detect_candidates(frame, 100, limit=3)
        self.assertEqual(len(poses), 2)
        self.assertEqual(model.landmarker.run.call_count, 2)
        np.testing.assert_allclose(
            [(pose[0].x, pose[0].y) for pose in poses], [(40, 100), (110, 110)]
        )
        self.assertEqual(len(model.detect_candidates(frame, 120, limit=1)), 1)
        self.assertEqual(model.detector.run.call_count, 2)

    def test_candidate_tracking_reuses_roi_only_for_one_matching_detection(self):
        model = self.model()
        model._anchors = np.zeros((2, 2), dtype=np.float32)
        boxes = np.zeros((2, 12), dtype=np.float32)
        boxes[:, :8] = [
            [40, 50, 20, 25, 40, 100, 40, 20],
            [110, 60, 20, 25, 110, 110, 110, 20],
        ]
        scores = np.array([3, -1], dtype=np.float32).reshape(1, 2, 1)
        model.detector_input = "input"
        model.detector = SimpleNamespace(run=Mock(return_value=(boxes[None], scores)))
        frame = np.zeros((224, 224, 3), np.uint8)
        self.assertAlmostEqual(model.detect_candidates(frame, 100, limit=3)[0][0].x, 40)
        boxes[0, (0, 4, 6)] += 7
        self.assertAlmostEqual(model.detect_candidates(frame, 120, limit=3)[0][0].x, 40)

        scores[0, 1, 0] = 1
        poses = model.detect_candidates(frame, 140, limit=3)
        self.assertEqual(len(poses), 2)
        self.assertAlmostEqual(poses[0][0].x, 47)
        self.assertIsNone(model._roi)

        scores[0, 1, 0] = -1
        self.assertAlmostEqual(model.detect_candidates(frame, 160, limit=3)[0][0].x, 47)
        boxes[0, (0, 4, 6)] += 7
        self.assertAlmostEqual(model.detect_candidates(frame, 500, limit=3)[0][0].x, 54)
        self.assertEqual(model.detector.run.call_count, 5)

    def test_situp_candidate_tracking_survives_confidence_order_changes_and_clears_on_loss(self):
        model = self.model()
        model._anchors = np.zeros((2, 2), dtype=np.float32)
        boxes = np.zeros((2, 12), dtype=np.float32)
        boxes[:, :8] = [
            [40, 50, 20, 25, 40, 100, 40, 20],
            [150, 60, 20, 25, 150, 110, 150, 20],
        ]
        scores = np.array([3, 1], dtype=np.float32).reshape(1, 2, 1)
        model.detector_input = "input"
        model.detector = SimpleNamespace(run=Mock(return_value=(boxes[None], scores)))
        frame = np.zeros((224, 224, 3), np.uint8)

        def positions(ms):
            poses = model.detect_candidates(
                frame, ms, limit=SITUP_POSE_LIMIT, track_candidates=True
            )
            return [round(pose[0].x) for pose in poses]

        self.assertEqual(positions(100), [40, 150])
        boxes[:, (0, 4, 6)] += 7
        scores[:, :, 0] = [1, 3]
        self.assertEqual(sorted(positions(120)), [40, 150])
        scores.fill(-1)
        _, confidence = model.landmarker.run.return_value
        confidence.fill(0.1)
        self.assertEqual(positions(300), [])
        self.assertEqual(model.landmarker.run.call_count, 6)
        confidence.fill(0.9)
        scores[0, 1, 0] = 1
        self.assertEqual(positions(320), [157])

    def test_situp_missing_box_uses_only_current_continuous_landmarks_away_from_others(self):
        model = self.model()
        model._anchors = np.zeros((2, 2), dtype=np.float32)
        boxes = np.zeros((2, 12), dtype=np.float32)
        boxes[:, :8] = [
            [40, 50, 20, 25, 40, 100, 40, 20],
            [150, 50, 20, 25, 150, 100, 150, 20],
        ]
        scores = np.array([3, 1], dtype=np.float32).reshape(1, 2, 1)
        model.detector_input = "input"
        model.detector = SimpleNamespace(run=Mock(return_value=(boxes[None], scores)))
        frame = np.zeros((224, 224, 3), np.uint8)

        def positions(ms):
            poses = model.detect_candidates(
                frame, ms, limit=SITUP_POSE_LIMIT, track_candidates=True
            )
            return [round(pose[0].x) for pose in poses]

        for bystander_x in (150, 76):
            with self.subTest(bystander_x=bystander_x):
                model.reset_tracking()
                boxes[1, (0, 4, 6)] = bystander_x
                scores[:, :, 0] = [3, -1]
                self.assertEqual(positions(100), [40])
                scores[:, :, 0] = [-1, 3]
                self.assertEqual(positions(120), [40, bystander_x])
        self.assertEqual(model.landmarker.run.call_count, 6)

    def test_situp_missing_box_discards_jumping_hip_even_with_high_landmark_confidence(self):
        model = self.model()
        frame = np.zeros((224, 224, 3), np.uint8)
        detection = np.array([[40, 100], [40, 20]])
        self.assertEqual(len(model._track_candidates(frame, [detection], SITUP_POSE_LIMIT, 100)), 1)

        raw, _ = model.landmarker.run.return_value
        raw.reshape(39, 5)[23:25, 0] = 190
        self.assertEqual(model._track_candidates(frame, [], SITUP_POSE_LIMIT, 120), [])

    def test_situp_ambiguous_detections_get_independent_crops(self):
        model = self.model()
        model._anchors = np.zeros((2, 2), dtype=np.float32)
        boxes = np.zeros((2, 12), dtype=np.float32)
        boxes[:, :8] = [
            [40, 50, 12, 25, 40, 100, 40, 20],
            [60, 50, 12, 25, 60, 100, 60, 20],
        ]
        scores = np.array([3, -1], dtype=np.float32).reshape(1, 2, 1)
        model.detector_input = "input"
        model.detector = SimpleNamespace(run=Mock(return_value=(boxes[None], scores)))
        frame = np.zeros((224, 224, 3), np.uint8)
        model.detect_candidates(frame, 100, limit=1, track_candidates=True)

        boxes[0, (0, 4, 6)] += 5
        scores[0, 1, 0] = 1
        poses = model.detect_candidates(frame, 120, limit=3, track_candidates=True)
        self.assertEqual([round(pose[0].x) for pose in poses], [40, 45, 60])

    def test_situp_duplicate_skeletons_are_merged_only_when_visible_joints_agree(self):
        first = [Landmark(0, 0, 0)] * 33
        for index, (x, y) in zip((11, 23, 25, 27), ((80, 100), (40, 100), (25, 80), (10, 100))):
            first[index] = Landmark(x, y, 0.9)
        duplicate = [Landmark(p.x + 3, p.y, p.visibility) for p in first]
        self.assertTrue(duplicate_pose(duplicate, first))
        duplicate[25] = Landmark(25, 60, 0.9)
        self.assertFalse(duplicate_pose(duplicate, first))

        first[0] = Landmark(90, 95, 0.9)
        duplicate[0] = Landmark(93, 95, 0.9)
        self.assertTrue(duplicate_pose(duplicate, first))
        duplicate[0] = Landmark(16, 92, 0.9)
        duplicate[11] = Landmark(26, 85, 0.9)
        self.assertTrue(duplicate_pose(duplicate, first))
        duplicate[11] = Landmark(5, 60, 0.9)
        self.assertFalse(duplicate_pose(duplicate, first))

    def test_situp_duplicate_with_shifted_head_requires_matching_legs(self):
        joints = (0, 11, 23, 25, 27)
        primary = [Landmark(0, 0, 0)] * 33
        duplicate = primary.copy()
        for index, original, shifted in zip(
            joints,
            ((519, 321), (503, 352), (531, 462), (590, 377), (650, 466)),
            ((551, 339), (526, 351), (529, 461), (586, 381), (656, 478)),
        ):
            primary[index] = Landmark(*original, 0.9)
            duplicate[index] = Landmark(*shifted, 0.9)
        self.assertTrue(duplicate_pose(duplicate, primary))

        for ankle in (Landmark(676, 482, 0.9), Landmark(656, 478, 0.4)):
            with self.subTest(ankle=ankle):
                duplicate[27] = ankle
                self.assertFalse(duplicate_pose(duplicate, primary))

    def test_situp_rejects_leg_detection_only_if_recrop_recovers_the_original_head(self):
        pose = [Landmark(0, 0, 0)] * 33
        for index, (x, y) in zip(
            (0, 11, 23, 25, 27), ((90, 95), (80, 100), (40, 100), (25, 80), (10, 100))
        ):
            pose[index] = Landmark(x, y, 0.9)
        candidate = pose.copy()
        candidate[0] = Landmark(95, 96, 0.9)
        candidate[23] = Landmark(51, 106, 0.9)
        self.assertTrue(pose_repeats_leg_detection(candidate, pose, (42, 102), (18, 91)))
        self.assertFalse(pose_repeats_leg_detection(candidate, pose, (42, 102), (70, 87)))
        candidate[0] = Landmark(18, 91, 0.9)
        self.assertFalse(pose_repeats_leg_detection(candidate, pose, (42, 102), (18, 91)))
        self.assertTrue(overlaps_tracked_body(candidate, pose))
        candidate[25] = Landmark(15, 65, 0.9)
        self.assertFalse(overlaps_tracked_body(candidate, pose))

    def test_overlapping_situp_detection_needs_an_independent_head(self):
        model = self.model()
        frame = np.zeros((224, 224, 3), np.uint8)
        primary_roi = np.array([[90, 100], [90, 25]])
        candidate_roi = np.array([[121, 99], [121, 23]])
        primary = [Landmark(0, 0, 0)] * 33
        for index, (x, y) in zip(
            (0, 11, 23, 25, 27), ((140, 100), (122, 100), (90, 100), (70, 84), (60, 100))
        ):
            primary[index] = Landmark(x, y, 0.9)
        candidate = primary.copy()
        candidate[11] = Landmark(129, 119, 0.9)
        candidate[23] = Landmark(103, 107, 0.9)
        for head, detection, expected_count in (
            ((146, 104), (75, 92), 1),
            ((172, 72), (172, 72), 2),
        ):
            with self.subTest(detection=detection):
                model.reset_tracking()
                model._roi = primary_roi
                candidate[0] = Landmark(*head, 0.9)
                model._acquire = Mock(return_value=(candidate, candidate_roi))
                poses = model._track_candidates(
                    frame, [candidate_roi], SITUP_POSE_LIMIT, 100, primary, [detection]
                )
                self.assertEqual(poses, [primary, candidate][:expected_count])

    def test_situp_candidates_use_horizontal_acquisition(self):
        model = self.model()
        model._anchors = np.zeros((1, 2), dtype=np.float32)
        boxes = np.zeros((1, 12), dtype=np.float32)
        boxes[0, :8] = [200, 180, 20, 20, 150, 180, 80, 175]
        model.detector_input = "input"
        model.detector = SimpleNamespace(
            run=Mock(return_value=(boxes[None], np.array([[[3]]], np.float32)))
        )
        wrong = [Landmark(0, 0, 0)] * 33
        right = wrong.copy()
        for index, wrong_xy, right_xy in (
            (11, (90, 190), (205, 190)),
            (23, (150, 180), (150, 180)),
            (25, (190, 180), (130, 140)),
            (27, (210, 190), (90, 180)),
        ):
            wrong[index] = Landmark(*wrong_xy, 1)
            right[index] = Landmark(*right_xy, 1)
        recovered_roi = np.array([[150, 180], [220, 185]])
        model._landmarks = Mock(side_effect=[(wrong, None), (right, recovered_roi)])
        frame = np.zeros((224, 224, 3), np.uint8)
        poses = model.detect_candidates(frame, 100, limit=SITUP_POSE_LIMIT, track_candidates=True)
        self.assertEqual(poses, [right])
        np.testing.assert_array_equal(model._landmarks.call_args.args[2], recovered_roi[1])

    def test_gpu_initialization_failure_explicitly_falls_back_to_single_cpu(self):
        cpu = SimpleNamespace(close=Mock())
        with (
            patch(
                "sport_vision.vision.single_pose.DirectMLPose",
                side_effect=ImportError("没有显卡运行时"),
            ),
            patch("sport_vision.vision.pose.create_detector", return_value=cpu) as create,
        ):
            with self.assertLogs("sport_vision.client", level="WARNING"):
                with SinglePoseDetector(Path("original.task")) as detector:
                    self.assertEqual(detector.backend["provider"], "CPUExecutionProvider")
                    self.assertIn("CPU", detector.backend["fallback_reason"])
                    create.assert_called_once_with(Path("original.task"), num_poses=1)
        cpu.close.assert_called_once()

    def test_situp_gpu_uses_multiple_candidates_and_cpu_fallback_keeps_the_limit(self):
        frame = np.zeros((224, 224, 3), np.uint8)
        poses = [[Landmark(2, 3, 0.9)], [Landmark(4, 5, 0.8)]]
        with (
            patch.object(DirectMLPose, "__init__", return_value=None),
            patch.object(
                DirectMLPose, "backend", {"provider": "DmlExecutionProvider"}, create=True
            ),
            patch.object(DirectMLPose, "detect_candidates", return_value=poses) as detect,
            SinglePoseDetector(Path("original.task"), num_poses=SITUP_POSE_LIMIT) as detector,
        ):
            self.assertEqual(detector.detect(frame, 100), poses)
            detect.assert_called_once_with(
                frame, 100, limit=SITUP_POSE_LIMIT, track_candidates=True
            )

        with (
            patch.object(DirectMLPose, "__init__", side_effect=ImportError),
            patch("sport_vision.vision.pose.create_detector") as create,
            patch("sport_vision.vision.pose.detect_poses", return_value=poses) as detect,
            self.assertLogs("sport_vision.client", level="WARNING"),
            SinglePoseDetector(Path("original.task"), num_poses=SITUP_POSE_LIMIT) as detector,
        ):
            self.assertEqual(detector.backend["provider"], "CPUExecutionProvider")
            create.assert_called_once_with(Path("original.task"), num_poses=SITUP_POSE_LIMIT)
            self.assertEqual(detector.detect(frame, 100), poses)
            detect.assert_called_once_with(create.return_value, frame, 100)

    def test_pullup_gpu_resizes_the_test_area_and_restores_original_coordinates(self):
        gpu = SimpleNamespace(
            backend={"provider": "DmlExecutionProvider"},
            detect_candidates=Mock(return_value=[[Landmark(400, 300, 0.9)]]),
            reset_tracking=Mock(),
        )
        with (
            patch("sport_vision.vision.pullup_vision.DirectMLPose", return_value=gpu),
            patch("sport_vision.vision.pullup_vision.mp.tasks.vision.FaceLandmarker"),
            PullUpVision(Path("pose.task"), Path("face.task"), prefer_gpu=True) as vision,
        ):
            frame = np.zeros((2160, 3840, 3), np.uint8)
            vision.set_bar(BarLine(1100, 200, 2900, 200), frame, region=(1000, 100, 3000, 1800))
            crop, offset = vision._inference_image(frame)
            poses = vision._poses(crop, 100, offset)
            self.assertEqual(crop.shape, (1970, 2400, 3))
            self.assertEqual(gpu.detect_candidates.call_args.args[0].shape, (788, 960, 3))
            self.assertEqual(gpu.detect_candidates.call_args.args[1], 100)
            self.assertEqual(gpu.detect_candidates.call_args.kwargs, {"limit": 3})
            self.assertEqual(poses, [[Landmark(1800, 750, 0.9)]])
            self.assertEqual(vision.backend["provider"], "DmlExecutionProvider")
            self.assertEqual(gpu.reset_tracking.call_count, 2)

    def test_pullup_gpu_initialization_failure_keeps_three_cpu_candidates(self):
        cpu = SimpleNamespace(close=Mock())
        with (
            patch(
                "sport_vision.vision.pullup_vision.DirectMLPose",
                side_effect=ImportError("没有显卡运行时"),
            ),
            patch("sport_vision.vision.pullup_vision.create_detector", return_value=cpu) as create,
            patch("sport_vision.vision.pullup_vision.mp.tasks.vision.FaceLandmarker"),
            self.assertLogs("sport_vision.client", level="WARNING"),
            PullUpVision(Path("pose.task"), Path("face.task"), prefer_gpu=True) as vision,
        ):
            self.assertEqual(vision.backend["provider"], "CPUExecutionProvider")
            self.assertIn("CPU", vision.backend["fallback_reason"])
            create.assert_called_once_with(Path("pose.task"), num_poses=3)
        cpu.close.assert_called_once()

    def test_custom_pullup_model_is_used_when_no_backend_is_requested(self):
        with (
            patch("sport_vision.vision.pullup_vision.DirectMLPose") as gpu,
            patch("sport_vision.vision.pullup_vision.create_detector") as create,
            patch("sport_vision.vision.pullup_vision.mp.tasks.vision.FaceLandmarker"),
            PullUpVision(Path("custom.task"), Path("face.task")) as vision,
        ):
            self.assertEqual(vision.backend["provider"], "CPUExecutionProvider")
            self.assertEqual(vision.backend["fallback_reason"], "")
            gpu.assert_not_called()
            create.assert_called_once_with(Path("custom.task"), num_poses=3)
