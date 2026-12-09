#!/usr/bin/env bash
set -euo pipefail

WINDOW_SIZE=""
SPLIT="val"
RUNS=1
SKIP_BASELINES=false

usage() {
  cat <<EOF
Usage: $(basename "$0") -w <window_size> [-s <split>] [-r <runs>] [--skip-baselines]

Options:
  -w, --window-size      Fixed window length in frames (required, e.g., 20)
  -s, --split            Dataset split to evaluate (default: val)
  -r, --runs             Number of timed latency runs to median-aggregate (default: 1)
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

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE}")/.." && pwd)"
RADARMOTR_DIR="${REPO_ROOT}/RadarMOTR"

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

echo "============================================================"
echo "Running HyTrack Oracle Pipeline (split=${SPLIT}, w=${WINDOW_SIZE}, runs=${RUNS})"
echo "============================================================"

# Step 1: Generate full-sequence baseline predictions
cd "${RADARMOTR_DIR}"
if [[ "$SKIP_BASELINES" == true ]]; then
  echo "[1/6] Skipping baseline prediction generation..."
else
  echo "[1/6] Generating full-sequence baseline predictions..."
  python eval.py with kf split="${SPLIT}" window_size=1 tracker_dirname=kf_baseline
  python eval.py with radarmotr resnet18 split="${SPLIT}" window_size=1 tracker_dirname=radarmotr_baseline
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
    python eval.py with hytrack resnet18 latency \
      split="${SPLIT}" \
      window_size=1 \
      selector=oracle \
      selector_window_size="${WINDOW_SIZE}" \
      oracle_labels_path="${LABELS_CSV}" \
      tracker_dirname="${HYTRACK_DIRNAME}" >/dev/null

    LATENCY_VALUES=()
    for ((i=1; i<=RUNS; i++)); do
      python eval.py with hytrack resnet18 latency \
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
    done

    # Write median COMBINED latency across timed runs back to latency_sequence_summary.csv
    python -c "
import numpy as np, pandas as pd
vals = [float(x) for x in '${LATENCY_VALUES[*]}'.split()]
df = pd.read_csv('${HYTRACK_OUT_DIR}/latency_sequence_summary.csv')
df.loc[df['sequence_id']=='COMBINED', 'mean_latency_ms'] = float(np.median(vals))
df.to_csv('${HYTRACK_OUT_DIR}/latency_sequence_summary.csv', index=False)
"
  else
    python eval.py with hytrack resnet18 latency \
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
