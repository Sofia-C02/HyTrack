from datasets.radartrack import RadarSequence
from research.selector.features import extract_frame_features


def test_extract_frame_features():
    sequence = RadarSequence('RadarMOTR/data/dataset/RDTrack/rdtrack-train/rdtrack0001')
    image, targets = sequence[0]
    proposals = targets['proposals']

    features = extract_frame_features(image, proposals)

    expected_features = {
        'detection_count',
        'mean_confidence',
        'std_confidence',
        'mean_box_area',
        'std_box_area',
        'mean_center_horizontal',
        'std_center_horizontal',
        'mean_center_vertical',
        'std_center_vertical',
        'mean_center_position',
        'std_center_position',
    }

    assert isinstance(features, dict)
    assert set(features.keys()) == expected_features
    assert all(isinstance(value, (int, float)) for value in features.values())
