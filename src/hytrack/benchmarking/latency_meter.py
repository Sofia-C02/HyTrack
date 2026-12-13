import csv
import json
import time
from collections.abc import Callable
from pathlib import Path
from statistics import mean
from typing import TypeVar

import numpy as np
import torch

T = TypeVar('T')


class LatencyMeter:
    """Collect and summarize latency measurements."""

    def __init__(self):
        self.latencies_ms: list[float] = []

    @staticmethod
    def _synchronize() -> None:
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def start(self) -> None:
        self._synchronize()
        self.start_time = time.perf_counter()

    def stop(self) -> None:
        self._synchronize()
        elapsed_ms = (time.perf_counter() - self.start_time) * 1000

        self.latencies_ms.append(elapsed_ms)

    def measure(self, function: Callable[..., T], *args) -> T:
        self.start()
        try:
            return function(*args)
        finally:
            self.stop()

    @staticmethod
    def _summarize(latencies_ms: list[float]) -> dict[str, float]:
        return {
            'n_frames': len(latencies_ms),
            'mean_latency_ms': mean(latencies_ms),
            'p95_latency_ms': np.percentile(latencies_ms, 95),
        }

    def summary(self) -> dict[str, float]:
        if not self.latencies_ms:
            raise ValueError('No latency measurements available.')

        return self._summarize(self.latencies_ms)


class SequenceLatencyMeter(LatencyMeter):
    """Collect per-frame latency measurements grouped by sequence."""

    def __init__(self, window_size=1):
        if not isinstance(window_size, int) or window_size < 1:
            raise ValueError('window_size must be a positive integer.')
        super().__init__()
        self.records = {}
        self.sequence_id = None
        self.window_size = window_size

    def set_sequence(self, sequence_id: str):
        self.sequence_id = sequence_id
        self.records[sequence_id] = {}

    def measure(self, function: Callable[..., T], *args) -> T:
        frame_idx = args[0]

        result = super().measure(function, *args)

        self.records[self.sequence_id][frame_idx] = self.latencies_ms[-1]

        return result

    def sequence_summary(self) -> dict:
        summaries = {}
        for sequence_id, frames in self.records.items():
            latencies_ms = list(frames.values())
            if not latencies_ms:
                continue

            summaries[sequence_id] = self._summarize(latencies_ms)

        return summaries

    def save_sequence_summary_csv(self, filepath: str) -> None:
        """Save per-sequence and combined latency summaries to CSV."""
        # Per sequence results
        rows = [
            {
                'sequence_id': sequence_id,
                **summary,
            }
            for sequence_id, summary in self.sequence_summary().items()
        ]
        # Combined results
        rows.append(
            {
                'sequence_id': 'COMBINED',
                **self.summary(),
            }
        )
        with Path(filepath).open('w', newline='') as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    'sequence_id',
                    'n_frames',
                    'mean_latency_ms',
                    'p95_latency_ms',
                ],
            )
            writer.writeheader()
            writer.writerows(rows)

    def window_summary(self) -> dict:
        if self.window_size == 1:
            records = self.records
        else:
            records = {}
            for sequence_id, frames in self.records.items():
                frame_items = sorted(frames.items())
                windows = []
                for i in range(0, len(frame_items), self.window_size):
                    window_frames = frame_items[i : i + self.window_size]

                    frame_indices = [frame_idx for frame_idx, _ in window_frames]
                    latencies_ms = [latency for _, latency in window_frames]
                    windows.append(
                        {
                            'window_id': len(windows) + 1,
                            'start_frame_idx': frame_indices[0],
                            'end_frame_idx': frame_indices[-1],
                            **self._summarize(latencies_ms),
                            'total_latency_ms': sum(latencies_ms),
                        }
                    )
                records[sequence_id] = {
                    'windows': windows,
                }
        output = {
            'window_size': self.window_size,
            'sequences': records,
        }

        return output

    def save_window_summary_json(self, filepath: str) -> None:
        """Save latency measurements grouped by sequence and window."""
        output = self.window_summary()

        with Path(filepath).open('w') as f:
            json.dump(output, f, indent=2)
