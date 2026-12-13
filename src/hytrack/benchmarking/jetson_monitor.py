import csv
import threading
import time
from collections.abc import Callable
from pathlib import Path
from statistics import mean
from typing import TypeVar

T = TypeVar('T')


# https://github.com/rbonghi/jetson_stats/blob/master/jtop/jtop.py
class JetsonMonitor:
    """Collect and summarize Jetson power and memory measurements."""

    def __init__(self, interval: float = 0.5):
        self.interval = interval
        self.samples: list[dict] = []
        self.thread = None
        self.stop_event = threading.Event()
        self.start_time = 0.0
        self.stop_time = 0.0

    def start(self) -> None:
        self.samples.clear()
        self.stop_event.clear()
        self.start_time = time.perf_counter()
        self.stop_time = self.start_time

        self.thread = threading.Thread(
            target=self._monitor,
            daemon=True,
        )
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join()
            self.thread = None
        self.stop_time = time.perf_counter()

    def measure(self, function: Callable[..., T], *args) -> T:
        self.start()
        try:
            return function(*args)
        finally:
            self.stop()

    def _monitor(self) -> None:
        from jtop import jtop

        with jtop() as jetson:
            while not self.stop_event.is_set() and jetson.ok():
                # RAM measurements in KB
                ram = jetson.memory['RAM']
                ram_used_mb = ram['used'] / 1024.0

                # Power measurements in mW
                power_data = jetson.power
                total_power_w = power_data['tot']['power'] / 1000.0

                # Individual power rails
                # Note: VDD_IN contains the same information as the total power above
                rails = {}
                for name, rail in power_data['rail'].items():
                    rail_total_power = rail['power']
                    rails[name] = {
                        'total_power_w': rail_total_power / 1000.0,
                    }

                self.samples.append(
                    {
                        'timestamp': time.perf_counter(),
                        'ram_used_mb': ram_used_mb,
                        'total_power_w': total_power_w,
                        'rails': rails,
                    }
                )
                self.stop_event.wait(self.interval)

    # E = P * t
    def calculate_total_energy(self) -> float:
        if not self.samples:
            return 0.0
        if len(self.samples) < 2:
            elapsed_s = max(0.0, self.stop_time - self.start_time)
            return self.samples[0]['total_power_w'] * elapsed_s

        total_energy = 0.0
        for i in range(len(self.samples) - 1):
            s1 = self.samples[i]
            s2 = self.samples[i + 1]

            delta_t = s2['timestamp'] - s1['timestamp']
            avg_power = (s1['total_power_w'] + s2['total_power_w']) / 2.0
            total_energy += avg_power * delta_t

        return total_energy

    @staticmethod
    def _summarize(
        samples: list[dict],
        n_frames: int,
        energy_j: float,
    ) -> dict:
        ram_values = [sample['ram_used_mb'] for sample in samples]
        power_values = [sample['total_power_w'] for sample in samples]

        rails_data: dict[str, list[float]] = {}
        for sample in samples:
            for name, rail in sample['rails'].items():
                rails_data.setdefault(name, []).append(rail['total_power_w'])

        mean_rails_power = {
            name: {'mean_power_w': mean(rail_total_power)}
            for name, rail_total_power in rails_data.items()
        }

        return {
            'n_frames': n_frames,
            'n_samples': len(samples),
            'mean_ram_mb': mean(ram_values),
            'peak_ram_mb': max(ram_values),
            'mean_power_w': mean(power_values),
            'peak_power_w': max(power_values),
            'rails': mean_rails_power,
            'energy_j': energy_j,
            'energy_per_frame_j': energy_j / n_frames,
        }

    def summary(self, n_frames: int) -> dict:
        if not self.samples:
            raise ValueError('No Jetson measurements available.')

        return self._summarize(self.samples, n_frames, self.calculate_total_energy())


class SequenceJetsonMonitor(JetsonMonitor):
    """Collect Jetson power and memory measurements grouped by sequence."""

    def __init__(self, interval: float = 0.5):
        super().__init__(interval=interval)
        self.records: dict[str, dict] = {}
        self.sequence_id: str | None = None

    def set_sequence(self, sequence_id: str) -> None:
        self.sequence_id = sequence_id
        self.records[sequence_id] = {
            'samples': [],
            'n_frames': 0,
            'energy_j': 0.0,
        }

    def record_sequence(self, n_frames: int) -> None:
        self.records[self.sequence_id] = {
            'samples': list(self.samples),
            'n_frames': n_frames,
            'energy_j': self.calculate_total_energy(),
        }

    def sequence_summary(self) -> dict[str, dict]:
        summaries = {}
        for sequence_id, frames in self.records.items():
            samples = frames['samples']
            if not samples:
                continue

            summaries[sequence_id] = self._summarize(
                samples,
                frames['n_frames'],
                frames['energy_j'],
            )

        return summaries

    def combined_summary(self) -> dict:
        # All samples across all sequences
        all_samples = []
        total_frames = 0
        total_energy = 0.0

        for sequence_data in self.records.values():
            all_samples.extend(sequence_data['samples'])
            total_frames += sequence_data['n_frames']
            total_energy += sequence_data['energy_j']

        if not all_samples:
            raise ValueError('No Jetson measurements available.')

        return self._summarize(all_samples, total_frames, total_energy)

    @staticmethod
    def _flatten_summary(summary: dict) -> dict:
        row = {k: v for k, v in summary.items() if k != 'rails'}
        for rail_name, rail_stats in summary['rails'].items():
            row[f'{rail_name}_mean_power_w'] = rail_stats['mean_power_w']
        return row

    def save_sequence_summary_csv(self, filepath: str) -> None:
        """Save per-sequence and combined Jetson summaries to CSV."""
        # Per sequence results
        rows = [
            {
                'sequence_id': sequence_id,
                **self._flatten_summary(summary),
            }
            for sequence_id, summary in self.sequence_summary().items()
        ]
        # Combined results
        rows.append(
            {
                'sequence_id': 'COMBINED',
                **self._flatten_summary(self.combined_summary()),
            }
        )
        with Path(filepath).open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
