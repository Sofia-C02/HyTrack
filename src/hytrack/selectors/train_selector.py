import warnings
from contextlib import nullcontext
from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scienceplots  # noqa: F401
import seaborn as sns
import shap
import xgboost as xgb
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

ID_COLUMNS = {'seq_id', 'window_id', 'Sequence'}
TARGET_COLUMNS = {
    'delta_HOTA',
    'delta_DetA',
    'delta_AssA',
    'delta_mean_latency_ms',
}
TREE_MODELS = {'rf_clf', 'lgbm_clf', 'xgb_clf'}
TAU = 0.0


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    excluded = ID_COLUMNS | TARGET_COLUMNS
    return [col for col in df.columns if col not in excluded]


def get_uncorrelated_columns(
    x_train: pd.DataFrame,
    rho_threshold: float = 0.90,
) -> list[str]:
    # Keep columns with at least 2 distinct non-missing values
    non_constant_cols = [
        col for col in x_train.columns if x_train[col].nunique(dropna=True) > 1
    ]

    # Impute NaNs using training-fold medians
    non_constant_df = x_train[non_constant_cols]
    imputed_cols = non_constant_df.fillna(non_constant_df.median())

    # Compute absolute Spearman correlation matrix
    corr, _ = spearmanr(imputed_cols)
    correlation_matrix = np.abs(corr)

    # Prioritize features with: 1) fewest NaNs first, then 2) lowest mean correlation
    nan_counts = non_constant_df.isna().sum().to_numpy()
    mean_corrs = correlation_matrix.mean(axis=1)
    priority_order = np.lexsort((mean_corrs, nan_counts))

    # Greedily keep features whose correlation with all kept features <= threshold
    kept_indices = []
    for idx in priority_order:
        if np.all(correlation_matrix[idx, kept_indices] <= rho_threshold):
            kept_indices.append(int(idx))

    # Preserve original DataFrame column order
    return [non_constant_cols[i] for i in sorted(kept_indices)]


def build_models_and_grids(seed: int = 42) -> dict[str, tuple[Pipeline, dict]]:
    # Define pipelines and hyperparameter search grids
    return {
        'lr_clf': (
            Pipeline(
                [
                    ('imp', SimpleImputer(strategy='median')),
                    ('scaler', StandardScaler()),
                    ('model', LogisticRegression(max_iter=1000, random_state=seed)),
                ]
            ),
            {
                'model__C': [0.05, 0.2, 0.5, 1.0, 2.0],
                'model__penalty': ['l2'],
            },
        ),
        'rf_clf': (
            Pipeline(
                [
                    ('imp', SimpleImputer(strategy='median')),
                    ('model', RandomForestClassifier(random_state=seed)),
                ]
            ),
            {
                'model__n_estimators': [100, 200],
                'model__max_depth': [2, 3, 4],
                'model__min_samples_leaf': [2, 3, 5],
            },
        ),
        'lgbm_clf': (
            Pipeline(
                [
                    ('imp', SimpleImputer(strategy='median')),
                    (
                        'model',
                        lgb.LGBMClassifier(
                            subsample=0.8,
                            subsample_freq=1,
                            colsample_bytree=0.8,
                            random_state=seed,
                            verbose=-1,
                        ),
                    ),
                ]
            ),
            {
                'model__n_estimators': [50, 100],
                'model__max_depth': [2, 3],
                'model__num_leaves': [4, 7],
                'model__min_child_samples': [3, 5],
                'model__learning_rate': [0.03, 0.05],
                'model__subsample_for_bin': [30, 50],
            },
        ),
        'xgb_clf': (
            Pipeline(
                [
                    ('imp', SimpleImputer(strategy='median')),
                    (
                        'model',
                        xgb.XGBClassifier(
                            colsample_bytree=0.8,
                            eval_metric='logloss',
                            random_state=seed,
                        ),
                    ),
                ]
            ),
            {
                'model__n_estimators': [50, 100],
                'model__max_depth': [2, 3],
                'model__min_child_weight': [2, 3, 5],
                'model__learning_rate': [0.03, 0.05],
                'model__subsample': [0.8, 1.0],
            },
        ),
    }


def compute_shap_mean_abs(
    fitted_pipe: Pipeline,
    x_val: pd.DataFrame,
    kept_columns: list[str],
) -> pd.Series:
    # Transform validation features
    x_transformed = fitted_pipe.named_steps['imp'].transform(x_val[kept_columns])
    model = fitted_pipe.named_steps['model']

    # Use XGBoost's built-in TreeSHAP
    if isinstance(model, xgb.XGBClassifier):
        dmat = xgb.DMatrix(x_transformed)
        contribs = model.get_booster().predict(dmat, pred_contribs=True)
        shap_values = contribs[:, :-1]
    else:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                'ignore',
                message=(
                    'LightGBM binary classifier with TreeExplainer shap values '
                    'output has changed'
                ),
                category=UserWarning,
            )
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(x_transformed)

        # Extract positive-class SHAP matrix across SHAP versions
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        elif shap_values.ndim == 3:
            shap_values = shap_values[:, :, 1]

    # Average absolute SHAP values across validation rows
    mean_abs = np.mean(np.abs(shap_values), axis=0)
    return pd.Series(mean_abs, index=kept_columns)


def select_features(
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    groups_train: np.ndarray,
    model_name: str,
    pipeline: Pipeline,
    rho_threshold: float = 0.90,
    max_k: int = 15,
    seed: int = 42,
) -> list[str]:
    # Drop constant and highly correlated features on outer x_train
    uncorr_cols = get_uncorrelated_columns(x_train, rho_threshold=rho_threshold)

    # Set up inner Leave-One-Sequence-Out (LOSO) CV across outer training sequences
    n_inner_splits = len(np.unique(groups_train))
    inner_gkf = GroupKFold(n_splits=n_inner_splits)

    permutation_records = []
    shap_records = []

    # Measure inner validation feature importance across sequence splits
    for inner_train_idx, inner_val_idx in inner_gkf.split(
        x_train[uncorr_cols], y_train, groups=groups_train
    ):
        x_inner_train = x_train.iloc[inner_train_idx][uncorr_cols]
        y_inner_train = y_train[inner_train_idx]
        x_inner_val = x_train.iloc[inner_val_idx][uncorr_cols]
        y_inner_val = y_train[inner_val_idx]

        pipe = clone(pipeline)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            pipe.fit(x_inner_train, y_inner_train)

        # Measure PR-AUC drop when each feature is shuffled on inner validation
        perm = permutation_importance(
            pipe,
            x_inner_val,
            y_inner_val,
            scoring='average_precision',
            n_repeats=5,
            random_state=seed,
        )
        permutation_records.append(pd.Series(perm.importances_mean, index=uncorr_cols))

        # Record mean absolute SHAP values as a tie-breaker for tree models
        if model_name in TREE_MODELS:
            shap_records.append(compute_shap_mean_abs(pipe, x_inner_val, uncorr_cols))

    # Rank features from best to worst using mean inner validation importance
    permutation_df = pd.DataFrame(permutation_records)
    shap_df = pd.DataFrame(shap_records) if shap_records else pd.DataFrame()

    ranking_df = pd.DataFrame(
        {
            'feature': uncorr_cols,
            'permutation_mean': [permutation_df[c].mean() for c in uncorr_cols],
            'shap_mean': [shap_df[c].mean() for c in uncorr_cols]
            if not shap_df.empty
            else 0.0,
        }
    ).sort_values(by=['permutation_mean', 'shap_mean'], ascending=False)

    ranked_features = ranking_df['feature'].tolist()

    # Sweep Top-k feature subsets across inner LOSO folds
    k_scores = []
    for k in range(1, min(max_k + 1, len(ranked_features) + 1)):
        sub_columns = ranked_features[:k]
        fold_aps = []

        for inner_train_idx, inner_val_idx in inner_gkf.split(
            x_train[sub_columns], y_train, groups=groups_train
        ):
            pipe = clone(pipeline)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                pipe.fit(
                    x_train.iloc[inner_train_idx][sub_columns], y_train[inner_train_idx]
                )

            preds = pipe.predict_proba(x_train.iloc[inner_val_idx][sub_columns])[:, 1]
            fold_aps.append(average_precision_score(y_train[inner_val_idx], preds))

        # Compute mean PR-AUC and standard error (SE) across inner sequence splits
        mean_ap = float(np.mean(fold_aps))
        se_ap = float(np.std(fold_aps, ddof=1) / np.sqrt(n_inner_splits))
        k_scores.append((k, mean_ap, se_ap))

    # Pick smallest k within 1 SE of the highest inner PR-AUC
    _, best_mean, best_se = max(k_scores, key=lambda item: item[1])
    target_ap = best_mean - best_se
    best_k = next(k for k, mean_ap, _ in k_scores if mean_ap >= target_ap)

    return ranked_features[:best_k]


def tune_hyperparameters(
    pipeline: Pipeline,
    param_grid: dict,
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    groups_train: np.ndarray,
) -> Pipeline:
    # Run inner LOSO GridSearchCV on outer training sequences
    n_inner_splits = len(np.unique(groups_train))
    inner_gkf = GroupKFold(n_splits=n_inner_splits)

    search = GridSearchCV(
        estimator=clone(pipeline),
        param_grid=param_grid,
        scoring='average_precision',
        cv=inner_gkf,
        n_jobs=-1,
        refit=True,
    )
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        search.fit(x_train, y_train, groups=groups_train)

    # Return winning pipeline on all outer training sequences
    return search.best_estimator_


def compute_evaluation_metrics(
    oof_scores: dict[str, np.ndarray],
    y: np.ndarray,
    threshold: float = 0.5,
) -> pd.DataFrame:
    # Evaluate PR-AUC, ROC-AUC, thresholded metrics on full OOF scores
    summary_rows = []
    for name, scores in oof_scores.items():
        ap = float(average_precision_score(y, scores))
        auc = float(roc_auc_score(y, scores))

        preds = (scores >= threshold).astype(int)
        prec = float(precision_score(y, preds, zero_division=0))
        rec = float(recall_score(y, preds, zero_division=0))
        f1 = float(f1_score(y, preds, zero_division=0))

        summary_rows.append(
            {
                'model': name,
                'oof_pr_auc': round(ap, 4),
                'oof_roc_auc': round(auc, 4),
                'oof_f1': round(f1, 4),
                'oof_precision': round(prec, 4),
                'oof_recall': round(rec, 4),
            }
        )
    return (
        pd.DataFrame(summary_rows)
        .sort_values(by='oof_pr_auc', ascending=False)
        .reset_index(drop=True)
    )


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    model_name: str = 'Model',
    threshold: float = 0.5,
) -> None:
    class_names = ['Kalman Filter (<= TAU)', 'RadarMOTR (> TAU)']

    y_pred = (y_scores >= threshold).astype(int)
    matrix = confusion_matrix(y_true, y_pred)

    disp = ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=class_names)
    _, ax = plt.subplots(figsize=(15, 12))
    disp.plot(ax=ax, include_values=True, cmap=plt.cm.Blues)
    ax.set_title(f'{model_name} Out-of-Fold Confusion Matrix (threshold={threshold})')
    plt.tight_layout()
    plt.show()


def plot_class_distribution(
    y: np.ndarray,
) -> None:
    class_names = {0: 'Kalman Filter (KF)', 1: 'RadarMOTR'}

    plot_labels = pd.Series(y).map(class_names)
    class_order = plot_labels.value_counts().index

    plt.figure(figsize=(8, 5))
    ax = sns.countplot(
        x=plot_labels,
        order=class_order,
        hue=plot_labels,
        hue_order=class_order,
        palette='husl',
        legend=False,
    )

    for container in ax.containers:
        ax.bar_label(container)

    ax.margins(y=0.10)
    plt.title('Optimal Tracker Distribution (delta_HOTA > 0)')
    plt.xlabel('Selected Tracker')
    plt.ylabel('Number of Windows')
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.show()


def plot_roc_curves(
    y_true: np.ndarray,
    oof_scores: dict[str, np.ndarray],
) -> None:
    model_names = [name for name in oof_scores if name != 'random_model']

    _, ax = plt.subplots(figsize=(8, 6))
    for name in model_names:
        RocCurveDisplay.from_predictions(
            y_true,
            oof_scores[name],
            name=name,
            ax=ax,
        )

    # Random guess
    ax.plot(
        [0, 1], [0, 1], linestyle='--', color='gray', label='Random Chance (AUC = 0.50)'
    )

    ax.set_title('Out-of-Fold ROC Curve Sweep Across Thresholds')
    ax.grid(alpha=0.5)
    ax.legend(loc='lower right')
    plt.tight_layout()
    plt.show()


# Offline
# Used to see which probability thresholds to sweep
def plot_threshold_tradeoff(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    model_name: str = 'Model',
) -> None:
    thresholds = np.linspace(0.1, 0.9, 81)
    precisions, recalls, f1s, usage_rates = [], [], [], []

    # Sweep thresholds
    for t in thresholds:
        preds = (y_scores >= t).astype(int)
        precisions.append(precision_score(y_true, preds, zero_division=0))
        recalls.append(recall_score(y_true, preds, zero_division=0))
        f1s.append(f1_score(y_true, preds, zero_division=0))
        usage_rates.append(preds.mean())

    _, ax = plt.subplots(figsize=(9, 5))
    ax.plot(thresholds, f1s, label='F1 Score', linewidth=2.5)
    ax.plot(thresholds, precisions, label='Precision', linestyle='--')
    ax.plot(thresholds, recalls, label='Recall', linestyle='--')
    ax.plot(
        thresholds, usage_rates, label='RadarMOTR Usage Rate', color='black', alpha=0.7
    )

    ax.set_title(f'{model_name} Offline Threshold Trade-Off Curve')
    ax.set_xlabel('Decision Threshold (t)')
    ax.set_ylabel('Score / RadarMOTR Activation Rate')
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.5)
    ax.legend(loc='best')
    plt.tight_layout()
    plt.show()


# Online
def plot_learned_tradeoff(
    learned_csv: Path,
    oracle_csv: Path,
    model_name: str = 'lr_clf',
    window_size: int = 20,
    output_png: Path | None = None,
    show: bool = True,
    ieee: bool = False,
) -> None:
    learned_df = pd.read_csv(learned_csv)
    oracle_df = pd.read_csv(oracle_csv)

    ctx = plt.style.context(['science', 'ieee', 'no-latex']) if ieee else nullcontext()
    figsize = (3.5, 2.5) if ieee else (8.5, 5.2)
    dpi = 300 if ieee else 150

    with ctx:
        fig, ax = plt.subplots(figsize=figsize, dpi=dpi)

        pareto_df = oracle_df[oracle_df['threshold_delta_HOTA'] >= 0.0]
        dominated_df = oracle_df[oracle_df['threshold_delta_HOTA'] <= 0.0]

        ax.plot(
            pareto_df['mean_latency_ms'],
            pareto_df['HOTA'],
            marker='o',
            markersize=3.6 if ieee else 6.0,
            linewidth=1.2 if ieee else 2.0,
            color='#0072B2',
            alpha=0.85 if ieee else 1.0,
            label=(
                'Oracle Frontier (τ ≥ 0)'
                if ieee
                else f'Oracle Frontier (w={window_size}, τ ≥ 0)'
            ),
        )
        ax.plot(
            dominated_df['mean_latency_ms'],
            dominated_df['HOTA'],
            marker='o',
            markersize=2.8 if ieee else 5.0,
            linestyle='--',
            linewidth=0.9 if ieee else 1.5,
            color='#0072B2',
            alpha=0.5 if ieee else 0.65,
            label=None if ieee else 'Oracle Suboptimal Region (τ < 0)',
        )

        oracle_tau0 = oracle_df[oracle_df['threshold_delta_HOTA'] == 0.0].iloc[0]
        tau0_unit = '%' if ieee else ' HOTA'
        ax.scatter(
            [oracle_tau0['mean_latency_ms']],
            [oracle_tau0['HOTA']],
            color='#0072B2',
            marker='*',
            s=65 if ieee else 150,
            edgecolor='black',
            linewidth=0.4 if ieee else 0.6,
            zorder=5,
            label=(
                f'Oracle τ=0 ({oracle_tau0["HOTA"]:.1f}{tau0_unit}, '
                f'{oracle_tau0["mean_latency_ms"]:.1f} ms)'
            ),
        )
        if not ieee:
            ax.annotate(
                f'Oracle τ=0 ({oracle_tau0["radarmotr_usage_pct"]:.0f}% RadarMOTR)',
                (oracle_tau0['mean_latency_ms'], oracle_tau0['HOTA']),
                textcoords='offset points',
                xytext=(-112, 6),
                fontsize=8.5,
                fontweight='bold',
                color='#005380',
            )

        if len(learned_df) == 1:
            row = learned_df.iloc[0]
            thresh = float(row['threshold'])
            ax.scatter(
                [row['mean_latency_ms']],
                [row['HOTA']],
                color='#E69F00',
                marker='D',
                s=45 if ieee else 95,
                edgecolor='black',
                linewidth=0.4 if ieee else 0.6,
                zorder=5,
                label=(
                    f'Learned {model_name} (t={thresh:.2f}: '
                    f'{row["HOTA"]:.1f}{tau0_unit}, '
                    f'{row["mean_latency_ms"]:.1f} ms)'
                ),
            )
            ax.annotate(
                f't={thresh:.2f}',
                (row['mean_latency_ms'], row['HOTA']),
                textcoords='offset points',
                xytext=(-12, -10) if ieee else (-18, -15),
                fontsize=6.5 if ieee else 8.5,
                fontweight='bold',
                color='#996600' if ieee else '#B27800',
            )
        else:
            sorted_learned = learned_df.sort_values(
                by=['mean_latency_ms', 'HOTA'], ascending=[True, False]
            )
            pareto_rows = []
            best_hota = -float('inf')
            for _, row in sorted_learned.iterrows():
                if row['HOTA'] > best_hota:
                    pareto_rows.append(row)
                    best_hota = row['HOTA']
            learned_pareto = pd.DataFrame(pareto_rows)

            ax.scatter(
                learned_df['mean_latency_ms'],
                learned_df['HOTA'],
                color='#E69F00',
                s=14 if ieee else 36,
                alpha=0.65,
                zorder=3,
                label=None if ieee else f'Learned {model_name} Sweep (t = 0.40–0.60)',
            )
            ax.plot(
                learned_pareto['mean_latency_ms'],
                learned_pareto['HOTA'],
                marker='o',
                markersize=3.8 if ieee else 6.0,
                linewidth=1.3 if ieee else 2.2,
                color='#E69F00',
                zorder=4,
                label=f'Learned {model_name} Frontier',
            )

            if ieee:
                label_offsets = {
                    0.40: (-10, -9),
                    0.48: (4, 3),
                    0.58: (-24, 4),
                    0.60: (-24, -8),
                }
            else:
                label_offsets = {
                    0.40: (-16, -14),
                    0.48: (-18, 8),
                    0.58: (-16, -15),
                    0.60: (-36, -12),
                }
            for _, row in learned_df.iterrows():
                thresh = round(float(row['threshold']), 2)
                if thresh in label_offsets:
                    ax.annotate(
                        f't={thresh:.2f}',
                        (row['mean_latency_ms'], row['HOTA']),
                        textcoords='offset points',
                        xytext=label_offsets[thresh],
                        fontsize=6.5 if ieee else 8.5,
                        fontweight='bold' if thresh in (0.48, 0.58) else 'normal',
                        color='#996600' if ieee else '#B27800',
                    )

        kf_only = oracle_df.iloc[-1]
        radarmotr_only = oracle_df.iloc[0]

        ax.scatter(
            [kf_only['mean_latency_ms']],
            [kf_only['HOTA']],
            color='#009E73',
            marker='v',
            s=40 if ieee else 95,
            edgecolor='black',
            linewidth=0.4 if ieee else 0.6,
            zorder=5,
            label=(
                f'KF Only ({kf_only["HOTA"]:.1f}{tau0_unit}, '
                f'{kf_only["mean_latency_ms"]:.1f} ms)'
            ),
        )
        ax.scatter(
            [radarmotr_only['mean_latency_ms']],
            [radarmotr_only['HOTA']],
            color='#D55E00',
            marker='X',
            s=40 if ieee else 95,
            edgecolor='black',
            linewidth=0.4 if ieee else 0.6,
            zorder=5,
            label=(
                f'RadarMOTR ({radarmotr_only["HOTA"]:.1f}{tau0_unit}, '
                f'{radarmotr_only["mean_latency_ms"]:.1f} ms)'
            ),
        )

        all_latencies = pd.concat(
            [oracle_df['mean_latency_ms'], learned_df['mean_latency_ms']]
        )
        all_hotas = pd.concat([oracle_df['HOTA'], learned_df['HOTA']])

        ax.set_xlim(0, all_latencies.max() * 1.12)
        y_mid = (all_hotas.min() + all_hotas.max()) / 2.0
        half_span = max((all_hotas.max() - all_hotas.min()) / 2.0 + 1.5, 3.0)
        ax.set_ylim(y_mid - half_span, y_mid + half_span)
        if not ieee:
            ax.set_title(
                'End-to-End HyTrack Learned Selector vs. Oracle Tradeoff '
                f'(w={window_size})',
                fontsize=12,
            )
        ax.set_xlabel('Mean Latency (ms / frame)', fontsize=8 if ieee else 10)
        ax.set_ylabel('Sequence HOTA (%)', fontsize=8 if ieee else 10)
        ax.grid(True, linestyle='--', alpha=0.35 if ieee else 0.5)
        ax.legend(loc='lower right', fontsize=5.6 if ieee else 8.5)

        fig.tight_layout()
        if output_png is not None:
            output_png.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(output_png, bbox_inches='tight')
            if ieee:
                fig.savefig(output_png.with_suffix('.pdf'), bbox_inches='tight')
        if show:
            plt.show()
        else:
            plt.close(fig)


def summarize_fold_consensus(
    summary_df: pd.DataFrame,
    fold_logs: dict[str, list[dict]],
    model_name: str | None = None,
) -> tuple[pd.Series, dict[str, object]]:
    if model_name is None:
        model_name = str(summary_df.loc[0, 'model'])

    logs = fold_logs[model_name]
    n_folds = len(logs)

    # Count how many folds each feature survived selection
    feature_counts = pd.Series(
        [feature for row in logs for feature in row['selected_features']]
    ).value_counts()

    # Find the majority-vote value for each tuned hyperparameter
    params_df = pd.json_normalize([row['best_params'] for row in logs])
    chosen_params = {
        col.removeprefix('model__'): params_df[col].mode().iloc[0]
        for col in params_df.columns
    }

    print(f'=== Winning Model: {model_name} ({n_folds} Folds) ===\n')
    print('Feature Selection Frequency:')
    for feature, count in feature_counts.items():
        print(f'  {feature}: {count}/{n_folds} folds')

    print('\nConsensus Hyperparameters (Majority Vote):')
    for param, val in chosen_params.items():
        win_count = int((params_df[f'model__{param}'] == val).sum())
        print(f'  {param}: {val} ({win_count}/{n_folds} folds)')

    return feature_counts, chosen_params


def run_nested_cv(
    df: pd.DataFrame,
    rho_threshold: float = 0.90,
    max_k: int = 15,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, list[dict]]]:
    feature_cols = get_feature_columns(df)
    X = df[feature_cols]
    y = (df['delta_HOTA'].to_numpy() > TAU).astype(int)
    groups = df['seq_id'].to_numpy()

    # Set up outer Leave-One-Sequence-Out (LOSO) CV across all sequences
    n_outer_splits = df['seq_id'].nunique()
    outer_gkf = GroupKFold(n_splits=n_outer_splits)

    models_and_grids = build_models_and_grids(seed=seed)
    oof_preds = {name: np.zeros(len(df), dtype=np.float64) for name in models_and_grids}
    fold_logs = {name: [] for name in models_and_grids}

    # Iterate through outer held-out sequences and candidate models
    total_steps = n_outer_splits * len(models_and_grids)
    with tqdm(total=total_steps, desc='Nested LOSO CV') as pbar:
        for fold_idx, (train_idx, val_idx) in enumerate(
            outer_gkf.split(X, y, groups=groups)
        ):
            x_train, x_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train = y[train_idx]
            groups_train = groups[train_idx]
            val_seq = groups[val_idx][0]

            for name, (pipeline, param_grid) in models_and_grids.items():
                pbar.set_postfix(
                    fold=f'{fold_idx + 1}/{n_outer_splits}',
                    seq=val_seq,
                    model=name,
                )

                # Model-specific feature selection on outer x_train
                best_features = select_features(
                    x_train=x_train,
                    y_train=y_train,
                    groups_train=groups_train,
                    model_name=name,
                    pipeline=pipeline,
                    rho_threshold=rho_threshold,
                    max_k=max_k,
                    seed=seed,
                )

                # Model-specific hyperparameter tuning on x_train[best_features]
                best_pipe = tune_hyperparameters(
                    pipeline=pipeline,
                    param_grid=param_grid,
                    x_train=x_train[best_features],
                    y_train=y_train,
                    groups_train=groups_train,
                )

                # Out-of-fold prediction
                oof_preds[name][val_idx] = best_pipe.predict_proba(
                    x_val[best_features]
                )[:, 1]

                # Log selected features and tuned hyperparameters for this outer fold
                fold_logs[name].append(
                    {
                        'outer_fold': fold_idx,
                        'val_seq_id': val_seq,
                        'n_selected_features': len(best_features),
                        'selected_features': best_features,
                        'best_params': {
                            k: best_pipe.get_params()[k] for k in param_grid
                        },
                    }
                )
                pbar.update(1)

    # Add uniform random baseline
    rng = np.random.default_rng(seed)
    oof_preds['random_model'] = rng.uniform(0.0, 1.0, size=len(df))

    summary_df = compute_evaluation_metrics(oof_preds, y)
    return summary_df, oof_preds, fold_logs
