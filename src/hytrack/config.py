from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]

with (PROJECT_ROOT / 'configs' / 'paths.yaml').open() as f:
    _config = yaml.safe_load(f)


def get_path(key: str) -> Path:
    return PROJECT_ROOT / _config[key]


# External
RADARMOTR_DIR = get_path('radarmotr_dir')
DATASET_DIR = get_path('dataset_dir')
MODEL_DIR = get_path('model_dir')

# Internal
OUTPUTS_DIR = PROJECT_ROOT / 'outputs'
