import argparse
from contextlib import nullcontext
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import scienceplots  # noqa: F401

from hytrack.config import OUTPUTS_DIR


def plot_window_ablation(
    window_sizes: list[int],
    split: str,
    output_png: Path,
    ieee: bool = False,
) -> Path:
    ctx = plt.style.context(['science', 'ieee', 'no-latex']) if ieee else nullcontext()
    figsize = (3.5, 2.5) if ieee else (8.5, 5.2)
    dpi = 300 if ieee else 150

    with ctx:
        fig, ax = plt.subplots(figsize=figsize, dpi=dpi)

        styles = {
            5: {'color': '#CC79A7', 'marker': 'o'},
            10: {'color': '#E69F00', 'marker': 's'},
            20: {'color': '#0072B2', 'marker': '^'},
            30: {'color': '#56B4E9', 'marker': 'D'},
        }

        kf_points = []
        radarmotr_points = []
        all_latencies = []
        all_hotas = []

        for w in window_sizes:
            csv_path = OUTPUTS_DIR / f'{split}_w{w}_oracle_curve.csv'
            if not csv_path.is_file():
                raise FileNotFoundError(f'Missing curve CSV: {csv_path}')

            df = pd.read_csv(csv_path)
            all_latencies.extend(df['mean_latency_ms'].tolist())
            all_hotas.extend(df['HOTA'].tolist())

            pareto_df = df[df['threshold_delta_HOTA'] >= 0.0]
            dominated_df = df[df['threshold_delta_HOTA'] <= 0.0]

            style = styles.get(w, {'color': None, 'marker': 'o'})
            color = style['color']
            marker = style['marker']

            if ieee:
                msize = 3.8
                lw = 1.3 if w == 20 else 0.95
                lbl = f'w = {w} (τ ≥ 0)'
            else:
                msize = 5.5
                lw = 2.2 if w == 20 else 1.6
                lbl = f'w = {w} frames (τ ≥ 0)'

            ax.plot(
                pareto_df['mean_latency_ms'],
                pareto_df['HOTA'],
                marker=marker,
                markersize=msize,
                linewidth=lw,
                alpha=1.0 if w == 20 else 0.85,
                color=color,
                label=lbl,
            )
            ax.plot(
                dominated_df['mean_latency_ms'],
                dominated_df['HOTA'],
                marker=marker,
                markersize=2.8 if ieee else 4.0,
                linestyle='--',
                linewidth=0.8 if ieee else 1.2,
                alpha=0.55,
                color=color,
            )

            kf_only = df.iloc[-1]
            radarmotr_only = df.iloc[0]
            kf_points.append((kf_only['mean_latency_ms'], kf_only['HOTA']))
            radarmotr_points.append(
                (radarmotr_only['mean_latency_ms'], radarmotr_only['HOTA'])
            )

            knee = df[df['threshold_delta_HOTA'] == 2.0]
            if not knee.empty:
                row = knee.iloc[0]
                ax.annotate(
                    f'w={w}' if ieee else f'w={w} (τ=2)',
                    (row['mean_latency_ms'], row['HOTA']),
                    textcoords='offset points',
                    xytext=(4, 3) if ieee else (6, 5),
                    fontsize=6.0 if ieee else 8.0,
                    color=color,
                )

        ax.scatter(
            [pt[0] for pt in kf_points],
            [pt[1] for pt in kf_points],
            color='#009E73',
            marker='v',
            s=36 if ieee else 75,
            edgecolor='black',
            linewidth=0.4 if ieee else 0.6,
            zorder=5,
            label='KF Only (τ = +∞)',
        )
        ax.scatter(
            [pt[0] for pt in radarmotr_points],
            [pt[1] for pt in radarmotr_points],
            color='#D55E00',
            marker='X',
            s=36 if ieee else 75,
            edgecolor='black',
            linewidth=0.4 if ieee else 0.6,
            zorder=5,
            label='RadarMOTR Only (τ = -∞)',
        )
        ax.plot(
            [],
            [],
            linestyle='--',
            color='#555555',
            linewidth=0.9 if ieee else 1.2,
            label='Suboptimal (τ < 0)' if ieee else 'Suboptimal Region (τ < 0)',
        )

        ax.set_xlim(0, max(all_latencies) * 1.12)
        ax.set_ylim(min(all_hotas) - 1.5, max(all_hotas) + 1.5)
        if not ieee:
            ax.set_title(
                f'End-to-End Oracle Accuracy vs. Latency Across Window Sizes ({split})',
                fontsize=12,
            )
        ax.set_xlabel('Mean Latency (ms / frame)', fontsize=8 if ieee else 10)
        ax.set_ylabel('Sequence HOTA (%)', fontsize=8 if ieee else 10)
        ax.grid(True, linestyle='--', alpha=0.35 if ieee else 0.5)
        ax.legend(loc='lower right', fontsize=5.5 if ieee else 8.5)

        output_png.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(output_png, bbox_inches='tight')
        if ieee:
            fig.savefig(output_png.with_suffix('.pdf'), bbox_inches='tight')
        plt.close(fig)
    return output_png


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Plot Oracle curves for multiple window sizes on one figure.'
    )
    parser.add_argument(
        '-w',
        '--windows',
        nargs='+',
        type=int,
        default=[5, 10, 20, 30],
        help='Window sizes to plot (default: 5 10 20 30)',
    )
    parser.add_argument(
        '-s',
        '--split',
        type=str,
        default='val',
        help='Dataset split prefix in outputs/ (default: val)',
    )
    parser.add_argument(
        '-n',
        '--name',
        type=str,
        default='val_window_ablation',
        help='Output filename prefix inside outputs/ (without .png)',
    )
    args = parser.parse_args()

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    out_png = OUTPUTS_DIR / f'{args.name}.png'
    plot_window_ablation(args.windows, args.split, out_png)
    print(f'Saved combined plot to {out_png}')


if __name__ == '__main__':
    main()
