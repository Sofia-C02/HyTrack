#!/usr/bin/env bash
set -euo pipefail

WINDOW_SIZE=""
SPLIT="val"
RUNS=1
MODEL_PATH=""
MODEL_TAG="lr_clf"
SINGLE_THRESHOLD=""
JETSON=false
SKIP_EXISTING=false

usage() {
  cat <<EOF
Usage: $(basename "$0") -w <window_size> [-m <model_path>] [-t <model_tag>] [-T <threshold>] [-s <split>] [-r <runs>] [--jetson] [--skip-existing]

Options:
  -w, --window-size    Fixed window length in frames (required, e.g., 20)
  -m, --model-path     Path to exported .joblib selector artifact (default: outputs/learned_selector_<tag>_w<w>_tau0.joblib)
  -t, --model-tag      Short model identifier used in output filenames (default: lr_clf)
  -T, --threshold      Single probability threshold to evaluate instead of sweeping [0.40, 0.60]
  -s, --split          Dataset split to evaluate (default: val)
  -r, --runs           Number of timed latency runs to median-aggregate (default: 1)
      --jetson         Enable Jetson power and memory monitoring (passes 'jetson' config to eval.py)
      --skip-existing  Skip threshold runs that already have metrics.md and latency_sequence_summary.csv
  -h, --help           Show this help message
EOF
  exit 1
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -w|--window-size)
      WINDOW_SIZE="$2"
      shift 2
      ;;
    -m|--model-path)
      MODEL_PATH="$2"
      shift 2
      ;;
    -t|--model-tag)
      MODEL_TAG="$2"
      shift 2
      ;;
    -T|--threshold)
      SINGLE_THRESHOLD="$2"
      shift 2
      ;;
    -s|--split)
      SPLIT="$2"
      shift 2
      ;;
    -r|--runs)
      RUNS="$2"
      shift 2
      ;;
    --jetson)
      JETSON=true
      shift
      ;;
    --skip-existing)
      SKIP_EXISTING=true
      shift
      ;;
    -h|--help)
      usage
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage
      ;;
  esac
done

if [[ -z "$WINDOW_SIZE" ]]; then
  echo "Error: --window-size (-w) is required." >&2
  usage
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RADARMOTR_DIR="${REPO_ROOT}/RadarMOTR"
mkdir -p "${REPO_ROOT}/outputs"

if [[ -z "$MODEL_PATH" ]]; then
  MODEL_PATH="${REPO_ROOT}/outputs/learned_selector_${MODEL_TAG}_w${WINDOW_SIZE}_tau0.joblib"
fi

DATASET_NAME="rdtrack-${SPLIT}"
TRACKER_BASE="data/trackers/${DATASET_NAME}"
ORACLE_CSV="${REPO_ROOT}/outputs/${SPLIT}_w${WINDOW_SIZE}_oracle_curve.csv"

format_thresh_tag() {
  echo "$1" | sed 's/\./p/g'
}

if [[ -n "$SINGLE_THRESHOLD" ]]; then
  THRESHOLDS=("$SINGLE_THRESHOLD")
  THRESH_TAG="$(format_thresh_tag "$SINGLE_THRESHOLD")"
  SUMMARY_CSV="${REPO_ROOT}/outputs/${SPLIT}_w${WINDOW_SIZE}_${MODEL_TAG}_t${THRESH_TAG}.csv"
  SUMMARY_PNG="${REPO_ROOT}/outputs/${SPLIT}_w${WINDOW_SIZE}_${MODEL_TAG}_t${THRESH_TAG}_tradeoff.png"
else
  THRESHOLDS=(0.4 0.42 0.44 0.46 0.48 0.5 0.52 0.54 0.56 0.58 0.6)
  SUMMARY_CSV="${REPO_ROOT}/outputs/${SPLIT}_w${WINDOW_SIZE}_${MODEL_TAG}_sweep.csv"
  SUMMARY_PNG="${REPO_ROOT}/outputs/${SPLIT}_w${WINDOW_SIZE}_${MODEL_TAG}_tradeoff.png"
fi

# Use OOF models when evaluating on validation split, full model on test split
if [[ "$SPLIT" == "val" ]]; then
  USE_OOF="True"
else
  USE_OOF="False"
fi

EVAL_CONFIGS=(hytrack resnet18 latency)
if [[ "$JETSON" == true ]]; then
  EVAL_CONFIGS+=(jetson)
fi

echo "============================================================"
echo "Running HyTrack Learned Selector (split=${SPLIT}, w=${WINDOW_SIZE}, model=${MODEL_TAG}, runs=${RUNS}, jetson=${JETSON})"
echo "Artifact: ${MODEL_PATH}"
echo "============================================================"

cd "${RADARMOTR_DIR}"

for THRESH in "${THRESHOLDS[@]}"; do
  TAG="$(format_thresh_tag "$THRESH")"
  HYTRACK_DIRNAME="hytrack_w${WINDOW_SIZE}_${MODEL_TAG}_t${TAG}"
  HYTRACK_OUT_DIR="${TRACKER_BASE}/${HYTRACK_DIRNAME}"

  if [[ "$SKIP_EXISTING" == true && -f "${HYTRACK_OUT_DIR}/metrics.md" && -f "${HYTRACK_OUT_DIR}/latency_sequence_summary.csv" ]]; then
    if [[ "$JETSON" == false || -f "${HYTRACK_OUT_DIR}/jetson_sequence_summary.csv" ]]; then
      echo "  -> Skipping existing run: ${HYTRACK_DIRNAME}"
      continue
    fi
  fi

  echo "  -> Threshold=${THRESH} (tag=${TAG})..."
  mkdir -p "${HYTRACK_OUT_DIR}"

  if [[ "$RUNS" -gt 1 ]]; then
    # Warmup pass (discarded)
    python eval.py with "${EVAL_CONFIGS[@]}" \
      split="${SPLIT}" \
      window_size=1 \
      selector=learned \
      selector_window_size="${WINDOW_SIZE}" \
      learned_model_path="${MODEL_PATH}" \
      selector_threshold="${THRESH}" \
      selector_use_oof="${USE_OOF}" \
      tracker_dirname="${HYTRACK_DIRNAME}" >/dev/null

    LATENCY_VALUES=()
    for ((i=1; i<=RUNS; i++)); do
      python eval.py with "${EVAL_CONFIGS[@]}" \
        split="${SPLIT}" \
        window_size=1 \
        selector=learned \
        selector_window_size="${WINDOW_SIZE}" \
        learned_model_path="${MODEL_PATH}" \
        selector_threshold="${THRESH}" \
        selector_use_oof="${USE_OOF}" \
        tracker_dirname="${HYTRACK_DIRNAME}" | awk '/^\| Sequence.*HOTA/,/^\| COMBINED/' > "${HYTRACK_OUT_DIR}/metrics.md"

      RUN_LAT_CSV="${HYTRACK_OUT_DIR}/latency_sequence_summary_run${i}.csv"
      cp "${HYTRACK_OUT_DIR}/latency_sequence_summary.csv" "${RUN_LAT_CSV}"

      LAT_VAL=$(python -c "import pandas as pd; df=pd.read_csv('${RUN_LAT_CSV}'); print(df[df['sequence_id']=='COMBINED'].iloc[0]['mean_latency_ms'])")
      LATENCY_VALUES+=("${LAT_VAL}")

      if [[ "$JETSON" == true && -f "${HYTRACK_OUT_DIR}/jetson_sequence_summary.csv" ]]; then
        cp "${HYTRACK_OUT_DIR}/jetson_sequence_summary.csv" "${HYTRACK_OUT_DIR}/jetson_sequence_summary_run${i}.csv"
      fi
    done

    # Write median COMBINED latency (and Jetson stats) across timed runs
    python -c "
from pathlib import Path
import numpy as np, pandas as pd

out_dir = Path('${HYTRACK_OUT_DIR}')
vals = [float(x) for x in '${LATENCY_VALUES[*]}'.split()]
df = pd.read_csv(out_dir / 'latency_sequence_summary.csv')
df.loc[df['sequence_id']=='COMBINED', 'mean_latency_ms'] = float(np.median(vals))
df.to_csv(out_dir / 'latency_sequence_summary.csv', index=False)

if '${JETSON}' == 'true' and (out_dir / 'jetson_sequence_summary.csv').is_file():
    run_dfs = [pd.read_csv(out_dir / f'jetson_sequence_summary_run{i}.csv') for i in range(1, ${RUNS} + 1)]
    j_df = pd.read_csv(out_dir / 'jetson_sequence_summary.csv')
    for col in ('mean_ram_mb', 'peak_ram_mb', 'mean_power_w', 'peak_power_w', 'energy_j', 'energy_per_frame_j'):
        if col in j_df.columns:
            col_vals = [float(r[r['sequence_id']=='COMBINED'].iloc[0][col]) for r in run_dfs]
            j_df.loc[j_df['sequence_id']=='COMBINED', col] = float(np.median(col_vals))
    j_df.to_csv(out_dir / 'jetson_sequence_summary.csv', index=False)
"
  else
    python eval.py with "${EVAL_CONFIGS[@]}" \
      split="${SPLIT}" \
      window_size=1 \
      selector=learned \
      selector_window_size="${WINDOW_SIZE}" \
      learned_model_path="${MODEL_PATH}" \
      selector_threshold="${THRESH}" \
      selector_use_oof="${USE_OOF}" \
      tracker_dirname="${HYTRACK_DIRNAME}" | awk '/^\| Sequence.*HOTA/,/^\| COMBINED/' > "${HYTRACK_OUT_DIR}/metrics.md"
  fi
done

# Aggregate metrics, latency, and optional Jetson stats across evaluated threshold(s)
cd "${REPO_ROOT}"
python -c "
from pathlib import Path
import pandas as pd
from hytrack.selectors.train_selector import plot_learned_tradeoff
from hytrack.tools.merge_metrics import md_to_csv

tracker_base = Path('RadarMOTR/${TRACKER_BASE}')
thresh_strs = '${THRESHOLDS[*]}'.split()

rows = []
for thresh_str in thresh_strs:
    tag = thresh_str.replace('.', 'p')
    run_dir = tracker_base / f'hytrack_w${WINDOW_SIZE}_${MODEL_TAG}_t{tag}'
    csv_path = run_dir / 'metrics.csv'
    md_to_csv(run_dir / 'metrics.md', csv_path)

    m_df = pd.read_csv(csv_path)
    comb_m = m_df[m_df['Sequence'] == 'COMBINED'].iloc[0]

    l_df = pd.read_csv(run_dir / 'latency_sequence_summary.csv')
    comb_l = l_df[l_df['sequence_id'] == 'COMBINED'].iloc[0]

    row = {
        'threshold': float(thresh_str),
        'HOTA': round(float(comb_m['HOTA']), 2),
        'DetA': round(float(comb_m['DetA']), 2),
        'AssA': round(float(comb_m['AssA']), 2),
        'mean_latency_ms': round(float(comb_l['mean_latency_ms']), 2),
        'p95_latency_ms': round(float(comb_l['p95_latency_ms']), 2),
    }

    jetson_csv = run_dir / 'jetson_sequence_summary.csv'
    if jetson_csv.is_file():
        j_df = pd.read_csv(jetson_csv)
        comb_j = j_df[j_df['sequence_id'] == 'COMBINED'].iloc[0]
        row['mean_power_w'] = round(float(comb_j['mean_power_w']), 3)
        row['peak_ram_mb'] = round(float(comb_j['peak_ram_mb']), 2)
        row['energy_per_frame_j'] = round(float(comb_j['energy_per_frame_j']), 4)

    rows.append(row)

summary = pd.DataFrame(rows)
summary_csv = Path('${SUMMARY_CSV}')
summary.to_csv(summary_csv, index=False)

oracle_csv = Path('${ORACLE_CSV}')
if oracle_csv.is_file():
    plot_learned_tradeoff(
        learned_csv=summary_csv,
        oracle_csv=oracle_csv,
        model_name='${MODEL_TAG}',
        window_size=${WINDOW_SIZE},
        output_png=Path('${SUMMARY_PNG}'),
        show=False,
    )

print('\n=== Learned Selector Summary (${SPLIT}, w=${WINDOW_SIZE}, model=${MODEL_TAG}) ===')
print(summary.to_string(index=False))
"

echo "============================================================"
echo "Done! Outputs saved to ${REPO_ROOT}/outputs/"
echo "  - ${SUMMARY_CSV}"
if [[ -f "${SUMMARY_PNG}" ]]; then
  echo "  - ${SUMMARY_PNG}"
fi
echo "============================================================"
