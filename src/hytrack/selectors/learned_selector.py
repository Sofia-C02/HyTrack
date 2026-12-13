import argparse
import warnings
from pathlib import Path

import joblib
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# All features selected across nested LOSO CV folds @ tau = 0.0
SELECTED_FEATURES_TAU0 = [
    'rv_dist_min_past_min',
    'gated_detections_mean_curr',
    'nis_mean_curr',
]

HYPERPARAMETERS = {
    'C': 0.05,
    'penalty': 'l2',
    'max_iter': 1000,
}


def _build_lr_pipeline(seed: int = 42) -> Pipeline:
    return Pipeline(
        [
            ('imp', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler()),
            (
                'model',
                LogisticRegression(
                    **HYPERPARAMETERS,
                    random_state=seed,
                ),
            ),
        ]
    )


def export_selector_artifact(
    features_csv: Path,
    output_path: Path,
    tau: float = 0.0,
    seed: int = 42,
) -> None:
    dataset = pd.read_csv(features_csv)
    X = dataset[SELECTED_FEATURES_TAU0]
    y = (dataset['delta_HOTA'].to_numpy() > tau).astype(int)
    groups = dataset['seq_id'].to_numpy()

    gkf = GroupKFold(n_splits=dataset['seq_id'].nunique())
    oof_models = {}

    # Fit per-sequence OOF models
    for train_idx, val_idx in gkf.split(X, y, groups=groups):
        x_train = X.iloc[train_idx]
        y_train = y[train_idx]
        val_seq = groups[val_idx[0]]
        pipe = _build_lr_pipeline(seed=seed)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            pipe.fit(x_train, y_train)
        oof_models[val_seq] = pipe

    # Fit full model on all training sequences for deployment
    full_model = _build_lr_pipeline(seed=seed)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        full_model.fit(X, y)

    artifact = {
        'features': list(SELECTED_FEATURES_TAU0),
        'tau': float(tau),
        'oof_models': oof_models,
        'full_model': full_model,
    }
    joblib.dump(artifact, output_path)


class LearnedSelector:
    def __init__(
        self,
        model_path: Path,
        window_size: int,
        threshold: float = 0.5,
        use_oof: bool = True,
    ):
        if not model_path.is_file():
            raise FileNotFoundError(
                f'Learned selector .joblib file not found at: {model_path}'
            )

        artifact = joblib.load(model_path)
        self.feature_cols = artifact['features']
        self.oof_models = artifact['oof_models']
        self.full_model = artifact['full_model']

        self.window_size = int(window_size)
        self.threshold = float(threshold)
        self.use_oof = bool(use_oof)

        self.current_seq_id = None
        self.active_model = self.full_model
        self.current_decision = True

    def reset(self, seq_id: str | None = None) -> None:
        self.current_seq_id = seq_id
        self.current_decision = True
        if self.use_oof and seq_id is not None:
            if seq_id not in self.oof_models:
                raise KeyError(f'No OOF model found for sequence "{seq_id}".')
            self.active_model = self.oof_models[seq_id]
        else:
            self.active_model = self.full_model

    def should_use_radarmotr(
        self,
        frame: int,
        boundary_features: dict[str, float] | None = None,
    ) -> bool:
        if (frame - 1) % self.window_size != 0:
            return self.current_decision

        row_df = pd.DataFrame(
            [[boundary_features[col] for col in self.feature_cols]],
            columns=self.feature_cols,
        )
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            prob = float(self.active_model.predict_proba(row_df)[0, 1])

        # Use RadarMOTR if probability surpasses threshold
        self.current_decision = prob >= self.threshold
        return self.current_decision


def main() -> None:
    parser = argparse.ArgumentParser(description='Export learned selector artifact.')
    parser.add_argument('-f', '--features', type=Path, required=True)
    parser.add_argument('-o', '--output', type=Path, required=True)
    parser.add_argument('--tau', type=float, default=0.0)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    export_selector_artifact(
        features_csv=args.features,
        output_path=args.output,
        tau=args.tau,
        seed=args.seed,
    )
    print(f'Saved learned selector artifact to {args.output}')


if __name__ == '__main__':
    main()
