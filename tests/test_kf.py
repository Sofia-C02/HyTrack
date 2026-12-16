from argparse import Namespace

import numpy as np
import torch
from trackers.kf import KFTracker
from trackers.util.kf import associate_detections_to_trackers


def test_association_rejects_pairs_beyond_distance_threshold():
    detections = np.array([[10.0, 10.0, 0]])
    trackers = np.array([[0.0, 0.0, 0]])

    matches, unmatched_dets, unmatched_trks = associate_detections_to_trackers(
        detections, trackers, dist_threshold=5.0
    )

    assert matches.shape == (0, 2)
    np.testing.assert_array_equal(unmatched_dets, [0])
    np.testing.assert_array_equal(unmatched_trks, [0])


def test_association_returns_accepted_pairs_once():
    detections = np.array([[1.0, 1.0, 0]])
    trackers = np.array([[0.0, 0.0, 0]])

    matches, unmatched_dets, unmatched_trks = associate_detections_to_trackers(
        detections, trackers, dist_threshold=5.0
    )

    assert matches.shape == (1, 2)
    np.testing.assert_array_equal(matches, [[0, 0]])
    assert len(unmatched_dets) == 0
    assert len(unmatched_trks) == 0


def test_kf_preserves_original_proposals():
    args = Namespace(
        max_age=1,
        min_hits=1,
        dist_threshold=5.0,
        range_resolution=1.0,
        velocity_resolution=1.0,
        fps=10,
    )

    tracker = KFTracker(args)

    class MockModel:
        def update(self, detections):
            return np.array([[0.0, 0.0, 1.0, 0.0]])

    tracker.model = MockModel()

    proposals = torch.tensor([[5.0, 5.0, 4.0, 4.0, 1.0]])
    original_proposals = proposals.clone()

    image = torch.ones((1, 10, 10))
    targets = {
        'orig_size': torch.tensor([10, 10]),
        'proposals': proposals,
    }

    tracker.track_frame(0, (image, targets))

    torch.testing.assert_close(proposals, original_proposals)
