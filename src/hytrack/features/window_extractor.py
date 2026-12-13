import warnings
from argparse import Namespace
from collections import deque
from collections.abc import Callable

import numpy as np
import numpy.typing as npt
import torch
from trackers.kf import KFTracker

# 24 frame-level features emitted by KFTracker.get_last_frame_stats()
FRAME_FEATURE_KEYS = (
    # Association Ambiguity (8)
    'association_ambiguity_rate',
    'gated_detections_max',
    'gated_detections_mean',
    'rv_dist_min',
    'rv_dist_mean',
    'low_confidence_association_rate',
    'proposal_iou_max',
    'proposal_iou_mean',
    # Kinematic Model Mismatch (6)
    'range_innovation_max',
    'range_innovation_mean',
    'velocity_innovation_max',
    'velocity_innovation_mean',
    'nis_max',
    'nis_mean',
    # Track Lifecycle (7)
    'active_tracks_count',
    'newborn_tracks_count',
    'dead_tracks_count',
    'coasting_tracks_count',
    'coasting_tracks_rate',
    'track_age_min',
    'track_age_mean',
    # Detection State (3)
    'proposal_count',
    'proposal_confidence_min',
    'proposal_confidence_mean',
)

# Each group below specifies which summary operation (mean, max, min, or sum)
# is applied across the previous `window_size` frames for those frame features.
AGGREGATE_PAST_BY_MEAN = (
    'association_ambiguity_rate',
    'gated_detections_mean',
    'rv_dist_mean',
    'low_confidence_association_rate',
    'proposal_iou_mean',
    'range_innovation_mean',
    'velocity_innovation_mean',
    'nis_mean',
    'active_tracks_count',
    'coasting_tracks_count',
    'coasting_tracks_rate',
    'track_age_mean',
    'proposal_count',
    'proposal_confidence_mean',
)

AGGREGATE_PAST_BY_MAX = (
    'gated_detections_max',
    'proposal_iou_max',
    'range_innovation_max',
    'velocity_innovation_max',
    'nis_max',
)

AGGREGATE_PAST_BY_MIN = (
    'rv_dist_min',
    'track_age_min',
    'proposal_confidence_min',
)

AGGREGATE_PAST_BY_SUM = (
    'newborn_tracks_count',
    'dead_tracks_count',
)

FEATURE_COLUMNS = (
    tuple(f'{key}_past_mean' for key in AGGREGATE_PAST_BY_MEAN)
    + tuple(f'{key}_past_max' for key in AGGREGATE_PAST_BY_MAX)
    + tuple(f'{key}_past_min' for key in AGGREGATE_PAST_BY_MIN)
    + tuple(f'{key}_past_sum' for key in AGGREGATE_PAST_BY_SUM)
    + tuple(f'{key}_curr' for key in FRAME_FEATURE_KEYS)
    + ('proposal_count_delta',)
)


# Convert RadarMOTR's standardized image and [0, 1] normalized proposals back
# to raw image intensities and pixel coordinates [cx, cy, w, h] for KFTracker.
def unnormalize_kf_inputs(
    data: tuple[torch.Tensor, dict[str, torch.Tensor]],
    img_mean: float,
    img_std: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    image, targets = data
    kf_image = image * img_std + img_mean

    kf_targets = targets.copy()
    kf_targets['proposals'] = targets['proposals'].clone()

    img_h, img_w = kf_targets['orig_size'].tolist()
    scale = kf_targets['proposals'].new_tensor([img_w, img_h, img_w, img_h])
    kf_targets['proposals'][:, :4] *= scale
    return kf_image, kf_targets


# Aggregate a list of floats with a NaN-aware reducer (e.g., np.nanmean),
# returning NaN if the list is empty without triggering RuntimeWarnings.
def _nan_reduce(
    values: list[float], func: Callable[[npt.NDArray[np.float64]], float | np.floating]
) -> float:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0 or np.all(np.isnan(arr)):
        return float(np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)
        return float(func(arr))


class WindowFeatureExtractor:
    def __init__(self, args: Namespace, window_size: int = 20):
        if window_size < 1:
            raise ValueError(f'window_size must be >= 1, got {window_size}')

        self.window_size = int(window_size)
        self.feature_extractor_kf = KFTracker(args)
        self.past_frame_stats = deque(maxlen=self.window_size)
        self.current_seq_id: str | None = None

    def is_window_start(self, frame: int) -> bool:
        return (frame - 1) % self.window_size == 0

    def get_window_key(self, frame: int) -> str:
        window_id = (frame - 1) // self.window_size + 1
        return f'{self.current_seq_id}_w{window_id:04d}'

    def _aggregate_boundary_features(
        self, current_stats: dict[str, float]
    ) -> dict[str, float]:
        window_features = {}
        window_history = list(self.past_frame_stats)

        # Cold start (Window 1): no prior frames exist yet
        if not window_history:
            for key in AGGREGATE_PAST_BY_MEAN:
                window_features[f'{key}_past_mean'] = float(np.nan)
            for key in AGGREGATE_PAST_BY_MAX:
                window_features[f'{key}_past_max'] = float(np.nan)
            for key in AGGREGATE_PAST_BY_MIN:
                window_features[f'{key}_past_min'] = float(np.nan)
            for key in AGGREGATE_PAST_BY_SUM:
                window_features[f'{key}_past_sum'] = float(np.nan)
            proposal_count_delta = 0.0
        else:
            for key in AGGREGATE_PAST_BY_MEAN:
                window_features[f'{key}_past_mean'] = _nan_reduce(
                    [frame_stats[key] for frame_stats in window_history], np.nanmean
                )
            for key in AGGREGATE_PAST_BY_MAX:
                window_features[f'{key}_past_max'] = _nan_reduce(
                    [frame_stats[key] for frame_stats in window_history], np.nanmax
                )
            for key in AGGREGATE_PAST_BY_MIN:
                window_features[f'{key}_past_min'] = _nan_reduce(
                    [frame_stats[key] for frame_stats in window_history], np.nanmin
                )
            for key in AGGREGATE_PAST_BY_SUM:
                window_features[f'{key}_past_sum'] = float(
                    np.nansum([frame_stats[key] for frame_stats in window_history])
                )

            past_mean_proposals = window_features['proposal_count_past_mean']
            if np.isnan(past_mean_proposals):
                proposal_count_delta = 0.0
            else:
                proposal_count_delta = float(
                    current_stats['proposal_count'] - past_mean_proposals
                )

        for key in FRAME_FEATURE_KEYS:
            window_features[f'{key}_curr'] = float(current_stats[key])
        window_features['proposal_count_delta'] = proposal_count_delta

        return window_features

    # Advance the background KFTracker by one frame, emit the 49-feature dict
    # on window start frames (1, 21, 41, ...) so the selector can decide,
    # and update the history buffer with the current stats.
    def update(
        self,
        frame: int,
        kf_data: tuple[torch.Tensor, dict[str, torch.Tensor]],
    ) -> dict[str, float] | None:
        self.feature_extractor_kf.track_frame(frame, kf_data)
        current_stats = self.feature_extractor_kf.get_last_frame_stats().copy()

        boundary_features = None
        if self.is_window_start(frame):
            boundary_features = self._aggregate_boundary_features(current_stats)

        # Keep only the most recent `window_size` frames
        self.past_frame_stats.append(current_stats)
        return boundary_features

    def reset(self, seq_id: str | None = None) -> None:
        self.feature_extractor_kf.reset(seq_id)
        self.past_frame_stats.clear()
        self.current_seq_id = seq_id
