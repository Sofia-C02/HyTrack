import argparse
from argparse import Namespace
from pathlib import Path

import pandas as pd
import yaml
from datasets.radartrack import (
    STANDARDIZATION,
    build_transforms,
    get_sequence_paths,
)
from eval import RadarDataset
from tqdm import tqdm

from hytrack.config import DATASET_DIR, RADARMOTR_DIR
from hytrack.features.window_extractor import (
    FEATURE_COLUMNS,
    WindowFeatureExtractor,
    unnormalize_kf_inputs,
)


# Load tracker settings
def load_hytrack_args(split: str) -> Namespace:
    cfg = {}
    config_files = (
        RADARMOTR_DIR / 'configs' / 'eval.yaml',
        RADARMOTR_DIR / 'configs' / 'trackers' / 'radarmotr.yaml',
        RADARMOTR_DIR / 'configs' / 'trackers' / 'kf.yaml',
        RADARMOTR_DIR / 'configs' / 'trackers' / 'hytrack.yaml',
    )
    for cfg_path in config_files:
        with cfg_path.open('r', encoding='utf-8') as f:
            cfg.update(yaml.safe_load(f) or {})

    cfg.setdefault('dataset', 'rdtrack')
    cfg['data_path'] = str(DATASET_DIR)
    cfg['split'] = split
    return Namespace(**cfg)


def extract_offline_features(
    split: str,
    window_size: int,
    deltas_csv: Path,
    output_csv: Path,
) -> pd.DataFrame:
    if not deltas_csv.is_file():
        raise FileNotFoundError(f'Deltas CSV not found: {deltas_csv}')

    args = load_hytrack_args(split=split)

    img_norm_stats = STANDARDIZATION[args.dataset]
    img_mean = float(img_norm_stats['mean'][0])
    img_std = float(img_norm_stats['std'][0])

    extractor = WindowFeatureExtractor(args=args, window_size=window_size)
    sequences = get_sequence_paths(args.data_path, args.dataset, split)
    transforms = build_transforms(args.dataset, split, args)

    rows = []
    for _, sequence in tqdm(sequences, desc=f'Extracting ({split})', unit='seq'):
        dataset = RadarDataset(sequence, transforms)
        seq_id = dataset.id
        extractor.reset(seq_id=seq_id)

        for idx in range(len(dataset)):
            frame = idx + 1
            raw_data = dataset[idx]
            # Unnormalize for KF (`augment_data: true`, `proposals_normalized: true`)
            kf_data = unnormalize_kf_inputs(raw_data, img_mean, img_std)

            # Build up the 20-frame history
            boundary_features = extractor.update(frame, kf_data)
            # Once we get to the boundary frame, we can add the features to rows
            if boundary_features is not None:
                window_id = (frame - 1) // window_size + 1
                row = {
                    'seq_id': seq_id,
                    'window_id': window_id,
                    'Sequence': extractor.get_window_key(frame),
                }
                row.update(boundary_features)
                rows.append(row)

    features_df = pd.DataFrame(rows)
    deltas_df = pd.read_csv(deltas_csv)
    deltas_df = deltas_df[deltas_df['Sequence'] != 'COMBINED'].copy()

    merged_df = pd.merge(
        features_df, deltas_df, on='Sequence', how='inner', validate='one_to_one'
    )
    if len(merged_df) != len(deltas_df):
        raise ValueError(
            f'Window count mismatch: extracted {len(features_df)} windows, '
            f'deltas CSV has {len(deltas_df)}, merged has {len(merged_df)}.'
        )

    delta_cols = deltas_df.columns.drop('Sequence')
    ordered_cols = ['seq_id', 'window_id', 'Sequence', *FEATURE_COLUMNS, *delta_cols]

    merged_df = merged_df[ordered_cols]
    merged_df.to_csv(output_csv, index=False)

    return merged_df


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Extract window-level features aligned with *_deltas.csv.'
    )
    parser.add_argument(
        '-s',
        '--split',
        type=str,
        required=True,
        help='Dataset split to extract (e.g., val).',
    )
    parser.add_argument(
        '-w',
        '--window-size',
        type=int,
        required=True,
        help='Window size in frames (e.g., 20).',
    )
    parser.add_argument(
        '--deltas',
        type=Path,
        required=True,
        help='Path to *_deltas.csv.',
    )
    parser.add_argument(
        '-o',
        '--output',
        type=Path,
        required=True,
        help='Output features CSV path.',
    )
    args = parser.parse_args()

    df = extract_offline_features(
        split=args.split,
        window_size=args.window_size,
        deltas_csv=args.deltas.resolve(),
        output_csv=args.output.resolve(),
    )
    print(
        f'Saved {len(df)} window rows ({len(FEATURE_COLUMNS)} features) '
        f'to {args.output}'
    )


if __name__ == '__main__':
    main()
