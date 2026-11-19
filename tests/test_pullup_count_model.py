import unittest

import numpy as np

from sport_vision.exercises.pullup_model import (
    activity_targets,
    cycle_targets,
    extract_blocks,
    fit_count_model,
    predict_count,
    prepare_signals,
)


def video_features(duration):
    timestamps = np.arange(round(duration * 10)) / 10
    phase = np.sin(2 * np.pi * timestamps)
    appearance = 128 + 50 * phase[:, None] * np.linspace(-1, 1, 768)
    return {
        "timestamps": timestamps,
        "frame_index": np.arange(len(timestamps)) * 3,
        "decoded_frames": len(timestamps) * 3,
        "appearance": appearance,
        "pose": np.full((len(timestamps), 33, 4), np.nan),
        "frame_size": np.array([640, 360]),
    }


class PullUpCountModelTest(unittest.TestCase):
    def test_shared_cycle_boundaries_across_windows_preserve_total_count(self):
        signals = prepare_signals(video_features(4))
        boundaries = np.array([0, 2, 4])
        # The shared boundary is at 1.5 seconds, and the second cycle crosses a window.
        targets = cycle_targets(signals, 4, boundaries, [15, 45, 45, 105])

        np.testing.assert_allclose(targets, [1.25, 0.75])
        np.testing.assert_allclose(
            activity_targets(signals, 4, boundaries, [15, 45, 45, 105]), [1.5, 1.5]
        )

    def test_fusion_can_fit_and_predict_without_detected_poses(self):
        blocks = [
            extract_blocks(prepare_signals(video_features(duration)), duration, 4)
            for duration in (4, 6)
        ]
        targets = [clip.durations for clip in blocks]
        model = fit_count_model(blocks, targets, feature_set="fusion", regularization=1)

        self.assertEqual([predict_count(model, clip) for clip in blocks], [4, 6])
