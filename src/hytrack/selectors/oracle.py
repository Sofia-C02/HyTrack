import argparse
from contextlib import nullcontext
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scienceplots  # noqa: F401

from hytrack.config import OUTPUTS_DIR
from hytrack.tools.merge_metrics import md_to_csv

# -inf: 100% RadarMOTR
# inf: 100% KF
# 0.0: RadarMOTR only when RadarMOTR strictly beats KF; otherwise KF.
ORACLE_THRESHOLDS = [-np.inf, -10.0, -5.0, 0.0, 2.0, 5.0, 10.0, 20.0, np.inf]


def format_tau_tag(tau: float) -> str:
    if np.isneginf(tau):
        return 'neg_inf'
    if np.isposinf(tau):
        return 'pos_inf'
    return f'{tau:g}'.replace('-', 'neg_').replace('.', 'p')


def generate_oracle_labels(
    deltas_csv: Path,
    threshold: float = 0.0,
    output_csv: Path | None = None,
) -> pd.DataFrame:
    df = pd.read_csv(deltas_csv)
    df = df[df['Sequence'] != 'COMBINED'].copy()

    use_radarmotr = df['delta_HOTA'] > threshold
    labels_df = pd.DataFrame(
        {
            'Sequence': df['Sequence'],
            'delta_HOTA': df['delta_HOTA'],
            'label': use_radarmotr.astype(int),
        }
    )

    if output_csv is not None:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        labels_df.to_csv(output_csv, index=False)

    return labels_df


class OracleSelector:
    """Window-level Oracle selector mapping (seq_id, frame) to 0 or 1."""

    def __init__(self, labels_csv: Path, window_size: int):
        if not labels_csv.is_file():
            raise FileNotFoundError(f'Oracle labels CSV not found: {labels_csv}')
        if window_size < 1:
            raise ValueError(f'window_size must be >= 1, got {window_size}')

        self.labels_csv = labels_csv
        self.window_size = int(window_size)

        df = pd.read_csv(self.labels_csv)
        if 'Sequence' not in df.columns or 'label' not in df.columns:
            raise ValueError(
                'Oracle labels CSV must contain "Sequence" and "label" columns: '
                f'{self.labels_csv}'
            )
        if df['Sequence'].duplicated().any():
            duplicates = df.loc[df['Sequence'].duplicated(), 'Sequence'].tolist()
            raise ValueError(
                f'Duplicate Oracle label keys in {self.labels_csv}: {duplicates}'
            )

        self.window_labels = {
            str(seq): int(label)
            for seq, label in zip(df['Sequence'], df['label'], strict=True)
        }
        for seq, label in self.window_labels.items():
            if label not in (0, 1):
                raise ValueError(f'Invalid label {label} for {seq}; expected 0 or 1.')

        self.current_seq_id: str | None = None

    def reset(self, seq_id: str | None = None) -> None:
        self.current_seq_id = seq_id

    def should_use_radarmotr(self, frame: int) -> bool:
        window_id = (frame - 1) // self.window_size + 1
        window_key = f'{self.current_seq_id}_w{window_id:04d}'
        return self.window_labels[window_key] == 1


def parse_combined_tracking(md_path: Path) -> dict[str, float]:
    csv_path = md_path.with_suffix('.csv')
    md_to_csv(md_path, csv_path)
    df = pd.read_csv(csv_path)
    combined = df[df['Sequence'] == 'COMBINED']
    if combined.empty:
        raise ValueError(f'Could not find COMBINED row in {md_path}')
    row = combined.iloc[0]
    return {
        'HOTA': round(float(row['HOTA']), 2),
        'DetA': round(float(row['DetA']), 2),
        'AssA': round(float(row['AssA']), 2),
    }


def parse_combined_latency(seq_summary_csv: Path) -> dict[str, float]:
    df = pd.read_csv(seq_summary_csv)
    combined = df[df['sequence_id'] == 'COMBINED']
    if combined.empty:
        raise ValueError(f'Could not find COMBINED row in {seq_summary_csv}')
    row = combined.iloc[0]
    return {
        'mean_latency_ms': round(float(row['mean_latency_ms']), 2),
        'p95_latency_ms': round(float(row['p95_latency_ms']), 2),
    }


def parse_combined_jetson(jetson_summary_csv: Path) -> dict[str, float]:
    if not jetson_summary_csv.is_file():
        return {}
    df = pd.read_csv(jetson_summary_csv)
    combined = df[df['sequence_id'] == 'COMBINED']
    if combined.empty:
        return {}
    row = combined.iloc[0]
    return {
        'mean_power_w': round(float(row['mean_power_w']), 3),
        'peak_ram_mb': round(float(row['peak_ram_mb']), 2),
        'energy_per_frame_j': round(float(row['energy_per_frame_j']), 4),
    }


def aggregate_oracle_results(
    deltas_csv: Path,
    tracker_base: Path,
    window_size: int,
) -> pd.DataFrame:
    records = []
    for tau in ORACLE_THRESHOLDS:
        tag = format_tau_tag(tau)
        labels_df = generate_oracle_labels(deltas_csv, threshold=tau)
        radarmotr_pct = 100.0 * labels_df['label'].mean()

        run_dir = tracker_base / f'hytrack_w{window_size}_oracle_{tag}'
        tracking = parse_combined_tracking(run_dir / 'metrics.md')
        latency = parse_combined_latency(run_dir / 'latency_sequence_summary.csv')
        jetson = parse_combined_jetson(run_dir / 'jetson_sequence_summary.csv')

        records.append(
            {
                'threshold_delta_HOTA': tau,
                'radarmotr_usage_pct': round(radarmotr_pct, 1),
                **tracking,
                **latency,
                **jetson,
            }
        )

    return pd.DataFrame(records)


def plot_oracle_curve(
    curve_df: pd.DataFrame,
    output_png: Path,
    ieee: bool = False,
) -> None:
    ctx = plt.style.context(['science', 'ieee', 'no-latex']) if ieee else nullcontext()
    figsize = (3.5, 2.5) if ieee else (8.5, 5.2)
    dpi = 300 if ieee else 150

    with ctx:
        fig, ax = plt.subplots(figsize=figsize, dpi=dpi)

        pareto_df = curve_df[curve_df['threshold_delta_HOTA'] >= 0.0]
        dominated_df = curve_df[curve_df['threshold_delta_HOTA'] <= 0.0]

        ax.plot(
            pareto_df['mean_latency_ms'],
            pareto_df['HOTA'],
            marker='o',
            markersize=3.8 if ieee else 6.0,
            linewidth=1.3 if ieee else 2.0,
            color='#0072B2',
            label=(
                'Oracle Frontier (τ ≥ 0)'
                if ieee
                else 'End-to-End HyTrack Oracle Frontier (τ ≥ 0)'
            ),
        )
        ax.plot(
            dominated_df['mean_latency_ms'],
            dominated_df['HOTA'],
            marker='o',
            markersize=3.0 if ieee else 5.0,
            linestyle='--',
            linewidth=0.9 if ieee else 1.5,
            color='#0072B2',
            alpha=0.65,
            label='Suboptimal (τ < 0)' if ieee else 'Suboptimal Region (τ < 0)',
        )

        kf_only = curve_df.iloc[-1]
        radarmotr_only = curve_df.iloc[0]

        if ieee:
            kf_label = (
                f'KF Only ({kf_only["HOTA"]:.1f}%, {kf_only["mean_latency_ms"]:.1f} ms)'
            )
            radarmotr_label = (
                f'RadarMOTR ({radarmotr_only["HOTA"]:.1f}%, '
                f'{radarmotr_only["mean_latency_ms"]:.1f} ms)'
            )
        else:
            kf_label = (
                f'Oracle τ=+∞ / KF ({kf_only["HOTA"]:.1f} HOTA, '
                f'{kf_only["mean_latency_ms"]:.1f} ms)'
            )
            radarmotr_label = (
                f'Oracle τ=-∞ / RadarMOTR ({radarmotr_only["HOTA"]:.1f} HOTA, '
                f'{radarmotr_only["mean_latency_ms"]:.1f} ms)'
            )

        ax.scatter(
            [kf_only['mean_latency_ms']],
            [kf_only['HOTA']],
            color='#009E73',
            marker='v',
            s=40 if ieee else 95,
            edgecolor='black',
            linewidth=0.4 if ieee else 0.65,
            zorder=5,
            label=kf_label,
        )
        ax.scatter(
            [radarmotr_only['mean_latency_ms']],
            [radarmotr_only['HOTA']],
            color='#D55E00',
            marker='X',
            s=40 if ieee else 95,
            edgecolor='black',
            linewidth=0.4 if ieee else 0.65,
            zorder=5,
            label=radarmotr_label,
        )

        if ieee:
            label_offsets = {
                0.0: (4, -2),
                2.0: (-22, 6),
                5.0: (-36, 4),
                10.0: (4, -6),
            }
        else:
            label_offsets = {
                0.0: (10, 0),
                2.0: (-38, 14),
                5.0: (-105, 5),
                10.0: (8, -10),
                20.0: (8, -10),
            }
        for _, row in curve_df.iterrows():
            tau = row['threshold_delta_HOTA']
            if tau in label_offsets:
                text = (
                    f'τ={tau:g}'
                    if ieee
                    else f'τ={tau:g} ({row["radarmotr_usage_pct"]:.0f}% RadarMOTR)'
                )
                ax.annotate(
                    text,
                    (row['mean_latency_ms'], row['HOTA']),
                    textcoords='offset points',
                    xytext=label_offsets[tau],
                    fontsize=6.5 if ieee else 8.5,
                )

        max_lat = curve_df['mean_latency_ms'].max()
        min_hota = curve_df['HOTA'].min()
        max_hota = curve_df['HOTA'].max()

        ax.set_xlim(0, max_lat * 1.12)
        ax.set_ylim(min_hota - 1.5, max_hota + 1.5)
        if not ieee:
            ax.set_title(
                'End-to-End HyTrack Oracle Accuracy vs. Latency Tradeoff',
                fontsize=12,
            )
        ax.set_xlabel('Mean Latency (ms / frame)', fontsize=8 if ieee else 10)
        ax.set_ylabel('Sequence HOTA (%)', fontsize=8 if ieee else 10)
        ax.grid(True, linestyle='--', alpha=0.35 if ieee else 0.5)
        ax.legend(loc='lower right', fontsize=5.8 if ieee else 8.5)

        output_png.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(output_png, bbox_inches='tight')
        if ieee:
            fig.savefig(output_png.with_suffix('.pdf'), bbox_inches='tight')
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Oracle label generator and curve plotter.'
    )
    subparsers = parser.add_subparsers(dest='command', required=True)

    labels_p = subparsers.add_parser(
        'labels', help='Generate 0/1 window labels from deltas CSV.'
    )
    labels_p.add_argument(
        '--deltas', type=Path, required=True, help='Path to *_deltas.csv'
    )
    labels_p.add_argument(
        '--threshold',
        type=float,
        default=0.0,
        help='delta_HOTA threshold tau (default: 0.0)',
    )
    labels_p.add_argument(
        '-o', '--output', type=Path, required=True, help='Output labels CSV path'
    )

    eval_p = subparsers.add_parser(
        'aggregate', help='Aggregate end-to-end HyTrack runs into curve CSV & plot.'
    )
    eval_p.add_argument(
        '--deltas', type=Path, required=True, help='Path to *_deltas.csv'
    )
    eval_p.add_argument(
        '--tracker-base',
        type=Path,
        required=True,
        help='Directory containing hytrack_w{w}_oracle_* outputs',
    )
    eval_p.add_argument('--window-size', type=int, required=True, help='Window size w')
    eval_p.add_argument(
        '-n', '--name', type=str, required=True, help='Output prefix in outputs/'
    )

    args = parser.parse_args()

    if args.command == 'labels':
        generate_oracle_labels(
            args.deltas, threshold=args.threshold, output_csv=args.output
        )
    elif args.command == 'aggregate':
        curve_df = aggregate_oracle_results(
            deltas_csv=args.deltas,
            tracker_base=args.tracker_base,
            window_size=args.window_size,
        )
        csv_out = OUTPUTS_DIR / f'{args.name}_curve.csv'
        png_out = OUTPUTS_DIR / f'{args.name}_tradeoff.png'
        csv_out.parent.mkdir(parents=True, exist_ok=True)
        curve_df.to_csv(csv_out, index=False)
        plot_oracle_curve(curve_df, png_out)


if __name__ == '__main__':
    main()
