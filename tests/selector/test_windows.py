from datasets.radartrack import RadarSequence
from research.selector.windows import extract_window_features


def test_extract_window_features():
    sequence = RadarSequence('RadarMOTR/data/dataset/RDTrack/rdtrack-train/rdtrack0001')
    window_size = 20

    windows = extract_window_features(sequence, window_size)

    assert len(windows) == len(sequence) // window_size
    assert all(len(window) == window_size for window in windows)
    assert all(
        isinstance(frame_features, dict)
        for window in windows
        for frame_features in window
    )
