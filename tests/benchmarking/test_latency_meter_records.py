from research.benchmarking import LatencyMeterRecords


def test_latency_meter_records():
    sequence_id = 'rdtrack0001'
    frames_idx = list(range(10))

    meter = LatencyMeterRecords()
    meter.set_sequence(sequence_id)

    def dummy_function(frame_idx):
        return frame_idx

    for frame_idx in frames_idx:
        result = meter.measure(dummy_function, frame_idx)
        assert result == frame_idx

    assert meter.sequence_id == sequence_id
    assert sequence_id in meter.records
    assert len(meter.records[sequence_id]) == len(frames_idx)
    assert [record['frame_idx'] for record in meter.records[sequence_id]] == frames_idx
    assert all(record['latency_ms'] >= 0 for record in meter.records[sequence_id])
