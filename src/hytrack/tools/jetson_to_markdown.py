from argparse import ArgumentParser
from pathlib import Path

import pandas as pd

JETSON_CSV_FILENAME = 'jetson_sequence_summary.csv'
COLUMN_NAMES = {
    'sequence_id': 'Sequence',
    'n_frames': 'Frames',
    'mean_ram_mb': 'Mean RAM (MB)',
    'peak_ram_mb': 'Peak RAM (MB)',
    'mean_power_w': 'Mean Power (W)',
    'energy_per_frame_j': 'Energy/Frame (J)',
}
SELECT_COLUMNS = [
    'Sequence',
    'Frames',
    'Mean RAM (MB)',
    'Peak RAM (MB)',
    'Mean Power (W)',
    'Energy/Frame (J)',
]


def to_markdown(tracker_dir: str):
    """Convert Jetson results to a markdown table ready to be copied.

    Args:
        tracker_dir (str): Path to the directory containing the Jetson results.
    """
    jetson_csv = Path(tracker_dir) / JETSON_CSV_FILENAME

    df = pd.read_csv(jetson_csv)
    df = df.rename(columns=COLUMN_NAMES)
    df = df[SELECT_COLUMNS]

    print(df.to_markdown(index=False, floatfmt='.3f'))


if __name__ == '__main__':
    parser = ArgumentParser(prog='Converts Jetson results into a markdown table.')
    parser.add_argument(
        'tracker_dir', type=str, help='Path to the evaluation directory of the tracker.'
    )

    args = parser.parse_args()

    to_markdown(args.tracker_dir)
