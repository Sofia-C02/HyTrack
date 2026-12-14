import argparse
from pathlib import Path

import pandas as pd

from hytrack.config import OUTPUTS_DIR
from hytrack.selectors.oracle import plot_oracle_curve
from hytrack.selectors.train_selector import plot_learned_tradeoff
from hytrack.tools.plot_window_ablation import plot_window_ablation


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Generate IEEE-formatted paper figures.'
    )
    parser.add_argument('-s', '--split', type=str, default='val')
    parser.add_argument('-w', '--window-size', type=int, default=20)
    parser.add_argument('-t', '--model-tag', type=str, default='lr_clf')
    parser.add_argument('-T', '--threshold', type=str, default=None)
    parser.add_argument('-o', '--output-dir', type=Path, default=OUTPUTS_DIR / 'ieee')
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    oracle_csv = OUTPUTS_DIR / f'{args.split}_w{args.window_size}_oracle_curve.csv'
    if oracle_csv.is_file():
        out_png = (
            args.output_dir / f'{args.split}_w{args.window_size}_oracle_tradeoff.png'
        )
        plot_oracle_curve(pd.read_csv(oracle_csv), out_png, ieee=True)
        print(f'Saved IEEE Oracle figure to {out_png.with_suffix(".pdf")}')

    if args.threshold is not None:
        thresh_tag = f't{args.threshold.replace(".", "p")}'
        learned_stem = f'{args.split}_w{args.window_size}_{args.model_tag}_{thresh_tag}'
    else:
        learned_stem = f'{args.split}_w{args.window_size}_{args.model_tag}_sweep'

    learned_csv = OUTPUTS_DIR / f'{learned_stem}.csv'
    if oracle_csv.is_file() and learned_csv.is_file():
        out_png = args.output_dir / f'{learned_stem}_tradeoff.png'
        plot_learned_tradeoff(
            learned_csv=learned_csv,
            oracle_csv=oracle_csv,
            model_name=args.model_tag,
            window_size=args.window_size,
            output_png=out_png,
            show=False,
            ieee=True,
        )
        print(f'Saved IEEE Learned figure to {out_png.with_suffix(".pdf")}')

    ablation_csvs = sorted(OUTPUTS_DIR.glob(f'{args.split}_w*_oracle_curve.csv'))
    if len(ablation_csvs) >= 2:
        windows = sorted(
            int(p.stem.split('_w')[1].split('_')[0]) for p in ablation_csvs
        )
        out_png = args.output_dir / f'{args.split}_window_ablation.png'
        plot_window_ablation(windows, args.split, out_png, ieee=True)
        print(f'Saved IEEE Window Ablation figure to {out_png.with_suffix(".pdf")}')


if __name__ == '__main__':
    main()
