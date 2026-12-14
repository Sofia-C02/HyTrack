#!/usr/bin/env bash
set -euo pipefail

WINDOW_SIZE=""
SPLIT="val"
RUNS=1
JETSON=false
SKIP_BASELINES=false

usage() {
  cat <<EOF
Usage: $(basename "$0") -w <window_size> [-s <split>] [-r <runs>] [--jetson] [--skip-baselines]

Options:
  -w, --window-size      Fixed window length in frames (required, e.g., 20)
  -s, --split            Dataset split to evaluate (default: val)
  -r, --runs             Number of timed latency runs to median-aggregate (default: 1)
      --jetson           Enable Jetson power and memory monitoring (passes 'jetson' config to eval.py)
      --skip-baselines   Skip Step 1 if kf_baseline and radarmotr_baseline already exist
  -h, --help             Show this help message
EOF
  exit 1
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -w|--window-size)
      WINDOW_SIZE="$2"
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
    --skip-baselines)
      SKIP_BASELINES=true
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

DATASET_NAME="rdtrack-${SPLIT}"
SOURCE_DATASET="data/dataset/RDTrack/${DATASET_NAME}"
SEQMAP_FILE="data/dataset/RDTrack/seqmaps/${DATASET_NAME}.txt"
DEST_DATASET="data/dataset/RDTrack/windowed-${DATASET_NAME}"
TRACKER_BASE="data/trackers/${DATASET_NAME}"

KF_BASE="${TRACKER_BASE}/kf_baseline"
RADARMOTR_BASE="${TRACKER_BASE}/radarmotr_baseline"
KF_WIN="kf_w${WINDOW_SIZE}"
RADARMOTR_WIN="radarmotr_w${WINDOW_SIZE}"

KF_OUT="${SPLIT}_${KF_WIN}"
RADARMOTR_OUT="${SPLIT}_${RADARMOTR_WIN}"
DELTAS_OUT="${SPLIT}_w${WINDOW_SIZE}_deltas"
ORACLE_OUT="${SPLIT}_w${WINDOW_SIZE}_oracle"

HYTRACK_EVAL_CONFIGS=(hytrack resnet18 latency)
if [[ "$JETSON" == true ]]; then
  HYTRACK_EVAL_CONFIGS+=(jetson)
fi

echo "============================================================"
echo "Running HyTrack Oracle Pipeline (split=${SPLIT}, w=${WINDOW_SIZE}, runs=${RUNS}, jetson=${JETSON})"
echo "============================================================"

# Step 1: Generate full-sequence baseline predictions & benchmark metrics
cd "${RADARMOTR_DIR}"
if [[ "$SKIP_BASELINES" == true ]]; then
  echo "[1/6] Skipping baseline prediction generation..."
else
  echo "[1/6] Generating full-sequence baseline predictions (${RUNS} run(s))..."
  KF_BASE_CONFIGS=(kf latency)
  RM_BASE_CONFIGS=(radarmotr resnet18 latency)
  if [[ "$JETSON" == true ]]; then
    KF_BASE_CONFIGS+=(jetson)
    RM_BASE_CONFIGS+=(jetson)
  fi

  run_full_baseline() {
    local DIRNAME="$1"
    shift
    local CONFIGS=("$@")
    local OUT_DIR="${TRACKER_BASE}/${DIRNAME}"
    mkdir -p "${OUT_DIR}"

    if [[ "$RUNS" -gt 1 ]]; then
      python eval.py with "${CONFIGS[@]}" split="${SPLIT}" window_size=1 tracker_dirname="${DIRNAME}" >/dev/null
      local LATENCY_VALUES=()
      for ((i=1; i<=RUNS; i++)); do
        python eval.py with "${CONFIGS[@]}" split="${SPLIT}" window_size=1 tracker_dirname="${DIRNAME}" | awk '/^\| Sequence.*HOTA/,/^\| COMBINED/' > "${OUT_DIR}/metrics.md"
        cp "${OUT_DIR}/latency_sequence_summary.csv" "${OUT_DIR}/latency_sequence_summary_run${i}.csv"
        LAT_VAL=$(python -c "import pandas as pd; df=pd.read_csv('${OUT_DIR}/latency_sequence_summary_run${i}.csv'); print(df[df['sequence_id']=='COMBINED'].iloc[0]['mean_latency_ms'])")
        LATENCY_VALUES+=("${LAT_VAL}")
        if [[ "$JETSON" == true && -f "${OUT_DIR}/jetson_sequence_summary.csv" ]]; then
          cp "${OUT_DIR}/jetson_sequence_summary.csv" "${OUT_DIR}/jetson_sequence_summary_run${i}.csv"
        fi
      done

      python -c "
from pathlib import Path
import numpy as np, pandas as pd

out_dir = Path('${OUT_DIR}')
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
      python eval.py with "${CONFIGS[@]}" split="${SPLIT}" window_size=1 tracker_dirname="${DIRNAME}" | awk '/^\| Sequence.*HOTA/,/^\| COMBINED/' > "${OUT_DIR}/metrics.md"
    fi
  }

  run_full_baseline "kf_baseline" "${KF_BASE_CONFIGS[@]}"
  run_full_baseline "radarmotr_baseline" "${RM_BASE_CONFIGS[@]}"

  cd "${REPO_ROOT}"
  python -c "
from pathlib import Path
import pandas as pd
from hytrack.selectors.oracle import parse_combined_jetson, parse_combined_latency, parse_combined_tracking

tracker_base = Path('RadarMOTR/${TRACKER_BASE}')
rows = []
for name, dirname in [('KF', 'kf_baseline'), ('RadarMOTR', 'radarmotr_baseline')]:
    run_dir = tracker_base / dirname
    rows.append({
        'tracker': name,
        **parse_combined_tracking(run_dir / 'metrics.md'),
        **parse_combined_latency(run_dir / 'latency_sequence_summary.csv'),
        **parse_combined_jetson(run_dir / 'jetson_sequence_summary.csv'),
    })
summary = pd.DataFrame(rows)
summary.to_csv('outputs/${SPLIT}_baselines.csv', index=False)
print('\n=== Standalone Baselines (${SPLIT}) ===')
print(summary.to_string(index=False))
"
  cd "${RADARMOTR_DIR}"
fi

# Step 2: Build windowed dataset & prediction directories
echo "[2/6] Building windowed dataset and prediction directories..."
python -m hytrack.tools.build_windowed_dataset \
  --source-dataset "${SOURCE_DATASET}" \
  --sequence-map "${SEQMAP_FILE}" \
  --kf-predictions "${KF_BASE}" \
  --radarmotr-predictions "${RADARMOTR_BASE}" \
  --destination-dataset "${DEST_DATASET}" \
  --tracker-output "${TRACKER_BASE}" \
  --window-size "${WINDOW_SIZE}"

# Step 3 & 4: Evaluate windowed metrics and convert/merge into .csv
echo "[3/6 & 4/6] Evaluating windowed metrics and converting to CSV (${RUNS} run(s))..."
if [[ "$RUNS" -gt 1 ]]; then
  echo "  -> Running warmup pass (discarded)..."
  python eval.py with kf latency split="${SPLIT}" window_size="${WINDOW_SIZE}" tracker_dirname="${KF_WIN}" >/dev/null
  python eval.py with radarmotr resnet18 latency split="${SPLIT}" window_size="${WINDOW_SIZE}" tracker_dirname="${RADARMOTR_WIN}" >/dev/null

  KF_LATENCY_CSVS=()
  RADARMOTR_LATENCY_CSVS=()
  for ((i=1; i<=RUNS; i++)); do
    echo "  -> Timed run ${i}/${RUNS}..."
    python eval.py with kf latency split="${SPLIT}" window_size="${WINDOW_SIZE}" tracker_dirname="${KF_WIN}" | awk '/^\| Sequence.*HOTA/,/^\| COMBINED/' > "${TRACKER_BASE}/${KF_WIN}/${KF_WIN}_metrics.md"
    python -m hytrack.tools.merge_metrics \
      "${TRACKER_BASE}/${KF_WIN}/${KF_WIN}_metrics.md" \
      "${TRACKER_BASE}/${KF_WIN}/latency_window_summary.json" \
      -n "${KF_OUT}_run${i}"
    KF_LATENCY_CSVS+=("${REPO_ROOT}/outputs/${KF_OUT}_run${i}_latency.csv")

    python eval.py with radarmotr resnet18 latency split="${SPLIT}" window_size="${WINDOW_SIZE}" tracker_dirname="${RADARMOTR_WIN}" | awk '/^\| Sequence.*HOTA/,/^\| COMBINED/' > "${TRACKER_BASE}/${RADARMOTR_WIN}/${RADARMOTR_WIN}_metrics.md"
    python -m hytrack.tools.merge_metrics \
      "${TRACKER_BASE}/${RADARMOTR_WIN}/${RADARMOTR_WIN}_metrics.md" \
      "${TRACKER_BASE}/${RADARMOTR_WIN}/latency_window_summary.json" \
      -n "${RADARMOTR_OUT}_run${i}"
    RADARMOTR_LATENCY_CSVS+=("${REPO_ROOT}/outputs/${RADARMOTR_OUT}_run${i}_latency.csv")
  done

  echo "  -> Aggregating per-window median latencies..."
  python -m hytrack.tools.aggregate_latency \
    "${KF_LATENCY_CSVS[@]}" \
    --tracking "${REPO_ROOT}/outputs/${KF_OUT}_run1_tracking.csv" \
    -n "${KF_OUT}"

  python -m hytrack.tools.aggregate_latency \
    "${RADARMOTR_LATENCY_CSVS[@]}" \
    --tracking "${REPO_ROOT}/outputs/${RADARMOTR_OUT}_run1_tracking.csv" \
    -n "${RADARMOTR_OUT}"
else
  python eval.py with kf latency split="${SPLIT}" window_size="${WINDOW_SIZE}" tracker_dirname="${KF_WIN}" | awk '/^\| Sequence.*HOTA/,/^\| COMBINED/' > "${TRACKER_BASE}/${KF_WIN}/${KF_WIN}_metrics.md"
  python -m hytrack.tools.merge_metrics \
    "${TRACKER_BASE}/${KF_WIN}/${KF_WIN}_metrics.md" \
    "${TRACKER_BASE}/${KF_WIN}/latency_window_summary.json" \
    -n "${KF_OUT}"

  python eval.py with radarmotr resnet18 latency split="${SPLIT}" window_size="${WINDOW_SIZE}" tracker_dirname="${RADARMOTR_WIN}" | awk '/^\| Sequence.*HOTA/,/^\| COMBINED/' > "${TRACKER_BASE}/${RADARMOTR_WIN}/${RADARMOTR_WIN}_metrics.md"
  python -m hytrack.tools.merge_metrics \
    "${TRACKER_BASE}/${RADARMOTR_WIN}/${RADARMOTR_WIN}_metrics.md" \
    "${TRACKER_BASE}/${RADARMOTR_WIN}/latency_window_summary.json" \
    -n "${RADARMOTR_OUT}"
fi

# Step 5: Compute per-window metric & latency deltas
cd "${REPO_ROOT}"
echo "[5/6] Computing per-window deltas (RadarMOTR - KF)..."
python -m hytrack.tools.compute_deltas \
  --kf "outputs/${KF_OUT}_merged.csv" \
  --radarmotr "outputs/${RADARMOTR_OUT}_merged.csv" \
  -n "${DELTAS_OUT}"

# Step 6: Generate 0/1 labels per threshold and evaluate HyTrack end-to-end
echo "[6/6] Running end-to-end HyTrack Oracle sweep (split=${SPLIT}, w=${WINDOW_SIZE})..."
THRESHOLDS=(-inf -10 -5 0 2 5 10 20 inf)

format_tau_tag() {
  case "$1" in
    -inf) echo "neg_inf" ;;
    inf)  echo "pos_inf" ;;
    *)    echo "$1" | sed 's/-/neg_/g; s/\./p/g' ;;
  esac
}

for TAU in "${THRESHOLDS[@]}"; do
  TAG="$(format_tau_tag "$TAU")"
  LABELS_CSV="${REPO_ROOT}/outputs/${SPLIT}_w${WINDOW_SIZE}_labels_${TAG}.csv"
  HYTRACK_DIRNAME="hytrack_w${WINDOW_SIZE}_oracle_${TAG}"
  HYTRACK_OUT_DIR="${RADARMOTR_DIR}/${TRACKER_BASE}/${HYTRACK_DIRNAME}"

  echo "  -> Threshold tau=${TAU} (tag=${TAG})..."
  cd "${REPO_ROOT}"
  python -m hytrack.selectors.oracle labels \
    --deltas "outputs/${DELTAS_OUT}.csv" \
    --threshold="${TAU}" \
    -o "${LABELS_CSV}"

  mkdir -p "${HYTRACK_OUT_DIR}"
  cd "${RADARMOTR_DIR}"
  if [[ "$RUNS" -gt 1 ]]; then
    # Warmup pass
    python eval.py with "${HYTRACK_EVAL_CONFIGS[@]}" \
      split="${SPLIT}" \
      window_size=1 \
      selector=oracle \
      selector_window_size="${WINDOW_SIZE}" \
      oracle_labels_path="${LABELS_CSV}" \
      tracker_dirname="${HYTRACK_DIRNAME}" >/dev/null

    LATENCY_VALUES=()
    for ((i=1; i<=RUNS; i++)); do
      python eval.py with "${HYTRACK_EVAL_CONFIGS[@]}" \
        split="${SPLIT}" \
        window_size=1 \
        selector=oracle \
        selector_window_size="${WINDOW_SIZE}" \
        oracle_labels_path="${LABELS_CSV}" \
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
    python eval.py with "${HYTRACK_EVAL_CONFIGS[@]}" \
      split="${SPLIT}" \
      window_size=1 \
      selector=oracle \
      selector_window_size="${WINDOW_SIZE}" \
      oracle_labels_path="${LABELS_CSV}" \
      tracker_dirname="${HYTRACK_DIRNAME}" | awk '/^\| Sequence.*HOTA/,/^\| COMBINED/' > "${HYTRACK_OUT_DIR}/metrics.md"
  fi
done

cd "${REPO_ROOT}"
python -m hytrack.selectors.oracle aggregate \
  --deltas "outputs/${DELTAS_OUT}.csv" \
  --tracker-base "RadarMOTR/${TRACKER_BASE}" \
  --window-size "${WINDOW_SIZE}" \
  -n "${ORACLE_OUT}"

# Optional Step 7: Plot combined window ablation if >= 2 window curves exist for this split
AVAILABLE_WINDOWS=()
for csv in outputs/${SPLIT}_w*_oracle_curve.csv; do
  if [[ -f "$csv" ]]; then
    w_val="${csv#outputs/${SPLIT}_w}"
    w_val="${w_val%_oracle_curve.csv}"
    AVAILABLE_WINDOWS+=("$w_val")
  fi
done

ABLATION_NOTE=""
if [[ "${#AVAILABLE_WINDOWS[@]}" -ge 2 ]]; then
  IFS=$'\n' SORTED_WINDOWS=($(sort -n <<<"${AVAILABLE_WINDOWS[*]}"))
  unset IFS
  echo "[7/7] Plotting combined window ablation across w=(${SORTED_WINDOWS[*]})..."
  python -m hytrack.tools.plot_window_ablation \
    -w "${SORTED_WINDOWS[@]}" \
    -s "${SPLIT}" \
    -n "${SPLIT}_window_ablation"
  ABLATION_NOTE="  - outputs/${SPLIT}_window_ablation.png"
fi

echo "============================================================"
echo "Done! Outputs saved to ${REPO_ROOT}/outputs/"
echo "  - outputs/${ORACLE_OUT}_curve.csv"
echo "  - outputs/${ORACLE_OUT}_tradeoff.png"
if [[ -n "$ABLATION_NOTE" ]]; then
  echo "${ABLATION_NOTE}"
fi
echo "============================================================"
