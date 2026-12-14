#!/usr/bin/env bash
set -euo pipefail

WINDOW_SIZE=""
SPLIT="val"
RUNS=1
THRESHOLD="0.48"
MODEL_TAG="lr_clf"
MODEL_PATH=""
JETSON=false
SKIP_EXISTING=false

usage() {
  cat <<EOF
Usage: $(basename "$0") -w <window_size> [-m <model_path>] [-t <model_tag>] [-T <threshold>] [-s <split>] [-r <runs>] [--jetson] [--skip-existing]

Options:
  -w, --window-size    Fixed window length in frames (required, e.g., 20)
  -m, --model-path     Path to exported .joblib selector artifact (default: outputs/learned_selector_<tag>_w<w>_tau0.joblib)
  -t, --model-tag      Short model identifier used in output filenames (default: lr_clf)
  -T, --threshold      Probability threshold for HyTrack + LearnedSelector (default: 0.48)
  -s, --split          Dataset split to evaluate (default: val)
  -r, --runs           Number of timed latency runs to median-aggregate (default: 1)
      --jetson         Enable Jetson power and memory monitoring (passes 'jetson' config to eval.py)
      --skip-existing  Skip runs that already have metrics.md and latency_sequence_summary_run<r>.csv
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
      THRESHOLD="$2"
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

if [[ -z "${WINDOW_SIZE}" ]]; then
  echo "Error: --window-size (-w) is required." >&2
  usage
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RADARMOTR_DIR="${REPO_ROOT}/RadarMOTR"
mkdir -p "${REPO_ROOT}/outputs"

DATASET_NAME="rdtrack-${SPLIT}"
TRACKER_BASE="${RADARMOTR_DIR}/data/trackers/${DATASET_NAME}"
THRESH_TAG="t${THRESHOLD//./p}"
SUMMARY_CSV="${REPO_ROOT}/outputs/${SPLIT}_w${WINDOW_SIZE}_quantization.csv"

if [[ -z "${MODEL_PATH}" ]]; then
  MODEL_PATH="${REPO_ROOT}/outputs/learned_selector_${MODEL_TAG}_w${WINDOW_SIZE}_tau0.joblib"
fi

if [[ "${SPLIT}" == "val" ]]; then
  USE_OOF="True"
else
  USE_OOF="False"
fi

EXTRA_CONFIGS=(latency)
if [[ "${JETSON}" == true ]]; then
  EXTRA_CONFIGS+=(jetson)
fi

echo "============================================================"
echo "Running HyTrack Quantization Benchmark (split=${SPLIT}, w=${WINDOW_SIZE}, model=${MODEL_TAG}, T=${THRESHOLD}, runs=${RUNS}, jetson=${JETSON})"
echo "Artifact: ${MODEL_PATH}"
echo "============================================================"

run_timed_eval() {
  local dir_name="$1"
  shift
  local out_dir="${TRACKER_BASE}/${dir_name}"
  mkdir -p "${out_dir}"

  if [[ "${SKIP_EXISTING}" == true && -f "${out_dir}/metrics.md" && -f "${out_dir}/latency_sequence_summary_run${RUNS}.csv" ]]; then
    if [[ "${JETSON}" == false || -f "${out_dir}/jetson_sequence_summary_run${RUNS}.csv" ]]; then
      echo "  -> Skipping existing run: ${dir_name}"
      return 0
    fi
  fi

  echo "  -> Evaluating ${dir_name} (runs=${RUNS})..."
  cd "${RADARMOTR_DIR}"

  if [[ "${RUNS}" -gt 1 ]]; then
    # Warmup pass (discarded)
    python eval.py with "$@" "${EXTRA_CONFIGS[@]}" \
      split="${SPLIT}" window_size=1 tracker_dirname="${dir_name}" >/dev/null
  fi

  for ((run=1; run<=RUNS; run++)); do
    python eval.py with "$@" "${EXTRA_CONFIGS[@]}" \
      split="${SPLIT}" window_size=1 tracker_dirname="${dir_name}" \
      | tee "${out_dir}/eval_run${run}.log" \
      | awk '/^\| Sequence.*HOTA/,/^\| COMBINED/' > "${out_dir}/metrics.md"

    cp "${out_dir}/latency_sequence_summary.csv" "${out_dir}/latency_sequence_summary_run${run}.csv"
    if [[ "${JETSON}" == true && -f "${out_dir}/jetson_sequence_summary.csv" ]]; then
      cp "${out_dir}/jetson_sequence_summary.csv" "${out_dir}/jetson_sequence_summary_run${run}.csv"
    fi
  done
  cd "${REPO_ROOT}"
}

PRECISIONS=("fp32" "fp16" "int8_ptq" "mixed")

# 1. Standalone RadarMOTR across all precisions
for prec in "${PRECISIONS[@]}"; do
  run_timed_eval "radarmotr_${prec}" radarmotr resnet18 precision="${prec}"
done

# 2. HyTrack + LearnedSelector across all precisions
if [[ -f "${MODEL_PATH}" ]]; then
  for prec in "${PRECISIONS[@]}"; do
    run_timed_eval "hytrack_w${WINDOW_SIZE}_${MODEL_TAG}_${THRESH_TAG}_${prec}" \
      hytrack resnet18 precision="${prec}" \
      selector=learned selector_window_size="${WINDOW_SIZE}" \
      learned_model_path="${MODEL_PATH}" \
      selector_threshold="${THRESHOLD}" selector_use_oof="${USE_OOF}"
  done
else
  echo "Warning: Selector artifact not found at ${MODEL_PATH}; skipping HyTrack quantization runs." >&2
fi

# 3. Aggregate accuracy, memory footprint (MB), latency, and Jetson telemetry
cd "${REPO_ROOT}"
python - <<PY
import glob, os, re
import numpy as np
import pandas as pd

split = "${SPLIT}"
tracker_base = "${TRACKER_BASE}"
window_size = "${WINDOW_SIZE}"
model_tag = "${MODEL_TAG}"
thresh_tag = "${THRESH_TAG}"
has_jetson = "${JETSON}" == "true"

entries = []
for prec in ("fp32", "fp16", "int8_ptq", "mixed"):
    entries.append(("RadarMOTR", prec, f"radarmotr_{prec}"))
for prec in ("fp32", "fp16", "int8_ptq", "mixed"):
    entries.append((f"HyTrack ({model_tag}, {thresh_tag})", prec, f"hytrack_w{window_size}_{model_tag}_{thresh_tag}_{prec}"))

rows = []
for tracker_label, prec, dirname in entries:
    d = os.path.join(tracker_base, dirname)
    md_path = os.path.join(d, "metrics.md")
    if not os.path.isfile(md_path):
        continue

    hota = deta = assa = loca = mota = motp = idf1 = np.nan
    with open(md_path) as f:
        for line in f:
            if line.startswith("| COMBINED"):
                parts = [p.strip() for p in line.strip("|").split("|")]
                hota, deta, assa, loca, mota, motp, idf1 = map(float, parts[1:8])

    mem_mb = np.nan
    log_path = os.path.join(d, "eval_run1.log")
    if os.path.isfile(log_path):
        with open(log_path) as f:
            m = re.search(r"weight\+buffer memory = ([0-9.]+) MB", f.read())
            if m:
                mem_mb = float(m.group(1))

    lat_files = sorted(glob.glob(os.path.join(d, "latency_sequence_summary_run*.csv")))
    mean_lats, p95_lats = [], []
    for lf in lat_files:
        df = pd.read_csv(lf)
        comb = df[df["sequence_id"] == "COMBINED"].iloc[0]
        mean_lats.append(float(comb["mean_latency_ms"]))
        p95_lats.append(float(comb["p95_latency_ms"]))

    row = {
        "tracker": tracker_label,
        "precision": prec,
        "HOTA": round(hota, 2),
        "DetA": round(deta, 2),
        "AssA": round(assa, 2),
        "LocA": round(loca, 2),
        "MOTA": round(mota, 2),
        "MOTP": round(motp, 2),
        "IDF1": round(idf1, 2),
        "model_mem_mb": mem_mb,
        "mean_latency_ms": round(float(np.median(mean_lats)), 2) if mean_lats else np.nan,
        "p95_latency_ms": round(float(np.median(p95_lats)), 2) if p95_lats else np.nan,
    }

    if has_jetson:
        jet_files = sorted(glob.glob(os.path.join(d, "jetson_sequence_summary_run*.csv")))
        powers, rams, energies = [], [], []
        for jf in jet_files:
            jdf = pd.read_csv(jf)
            comb = jdf[jdf["sequence_id"] == "COMBINED"].iloc[0]
            powers.append(float(comb["mean_power_w"]))
            rams.append(float(comb["peak_ram_mb"]))
            energies.append(float(comb["energy_per_frame_j"]))
        row["mean_power_w"] = round(float(np.median(powers)), 3) if powers else np.nan
        row["peak_ram_mb"] = round(float(np.median(rams)), 2) if rams else np.nan
        row["energy_per_frame_j"] = round(float(np.median(energies)), 4) if energies else np.nan

    rows.append(row)

out_df = pd.DataFrame(rows)
out_csv = "${SUMMARY_CSV}"
out_df.to_csv(out_csv, index=False)
print("\n=== Quantization & Joint HyTrack Summary (${SPLIT}, w=${WINDOW_SIZE}, model=${MODEL_TAG}, T=${THRESHOLD}) ===")
print(out_df.to_string(index=False))
PY

echo "============================================================"
echo "Done! Outputs saved to ${REPO_ROOT}/outputs/"
echo "  - ${SUMMARY_CSV}"
echo "============================================================"
