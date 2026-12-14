# Quantization & Joint HyTrack

## Automated Evaluation
> **Prerequisites:** Before running `run_quantization_pipeline.sh`, ensure you have already exported the trained selector artifact `outputs/learned_selector_<tag>_w<w>_tau0.joblib` (see `docs/learned_pipeline.md`). On the first `int8_ptq` or `mixed` run, `RadarMOTRTracker` calibrates activation scales on 64 frames of `rdtrack-train` and caches them at `RadarMOTR/data/models/radarmotr_r18_int8_calib.pt`.

Run from `HyTrack/` to evaluate all four precision modes (`fp32`, `fp16`, `int8_ptq`, `mixed`) across both standalone `RadarMOTR` and `HyTrack + LearnedSelector`:

```bash
# Validation split (w=20, t=0.48, 3 timed runs, OOF enabled automatically)
./scripts/run_quantization_pipeline.sh -w 20 -s val -T 0.48 -r 3

# Enable Jetson power and memory monitoring on Orin Nano
./scripts/run_quantization_pipeline.sh -w 20 -s val -T 0.48 -r 3 --jetson

# Final held-out test evaluation on Jetson Orin Nano (automatically switches to full_model)
./scripts/run_quantization_pipeline.sh -w 20 -s test -T 0.48 -r 3 --jetson

# Resume an interrupted run without re-evaluating completed configurations
./scripts/run_quantization_pipeline.sh -w 20 -s test -T 0.48 -r 3 --jetson --skip-existing
```

* `-w, --window-size`: Fixed window length in frames used by `HyTrack` (required, e.g., `20`).
* `-m, --model-path`: Path to the exported `.joblib` selector artifact (default: `outputs/learned_selector_<tag>_w<w>_tau0.joblib`).
* `-t, --model-tag`: Short model identifier used in output directory and CSV names (default: `lr_clf`).
* `-T, --threshold`: Operating probability threshold locked in from validation (default: `0.48`).
* `-s, --split`: Dataset split (`val` sets `selector_use_oof=True`; `test` sets `selector_use_oof=False`).
* `-r, --runs`: Number of timed latency runs to median-aggregate (default: `1`; runs 1 discarded warmup pass when `> 1`).
* `--jetson`: Enable Jetson power and memory monitoring (passes `jetson` config to `eval.py` and adds `mean_power_w`, `peak_ram_mb`, and `energy_per_frame_j` to the summary CSV).
* `--skip-existing`: Skip precision configurations that already have `metrics.md` and `latency_sequence_summary_run<r>.csv`.

> **Note on Output Naming:** When using `run_quantization_pipeline.sh`, the aggregated summary table in `HyTrack/outputs/` is saved as `<split>_w<window_size>_quantization.csv` (e.g., `val_w20_quantization.csv` or `test_w20_quantization.csv`).

---

## Precision Configurations Evaluated

| Precision | Backbone (`ResNet-18`) | Transformer FFNs | Attention (`MSDeformAttn`, `MHA`) & Heads | Numerical Guards (`FP32`) |
| --- | --- | --- | --- | --- |
| `fp32` | FP32 | FP32 | FP32 | Full network |
| `fp16` | FP16 (AMP) | FP16 (AMP) | FP16 (AMP) | `FrozenBatchNorm2d`, `input_proj`, `MSDeformAttn` sampling, `inverse_sigmoid`, `QIMv2` |
| `mixed` | INT8 (`W8A8` PTQ) | INT8 (`W8A8` PTQ) | FP16 (AMP) | Same FP32 guards + FP16 attention/heads |
| `int8_ptq` | INT8 (`W8A8` PTQ) | INT8 (`W8A8` PTQ) | INT8 (`W8A8` PTQ, excl. `out_proj`) | Same FP32 guards |

---

## 1. Evaluate Standalone `RadarMOTR` Across Precisions
Run from `RadarMOTR/` to evaluate standalone `RadarMOTR` for each precision mode (`fp32`, `fp16`, `int8_ptq`, `mixed`; append `jetson` on Orin Nano to record `jetson_sequence_summary.csv`):

```bash
mkdir -p data/trackers/rdtrack-val/radarmotr_mixed

python eval.py with radarmotr resnet18 latency \
  split=val \
  window_size=1 \
  precision=mixed \
  tracker_dirname=radarmotr_mixed \
  | tee data/trackers/rdtrack-val/radarmotr_mixed/eval_run1.log \

  | awk '/^\| Sequence.*HOTA/,/^\| COMBINED/' > data/trackers/rdtrack-val/radarmotr_mixed/metrics.md
```

**Outputs created (inside `RadarMOTR/`):**
* **Calibration Cache (on first `int8_ptq` or `mixed` run):** `data/models/radarmotr_r18_int8_calib.pt`
* **Standalone Predictions & Telemetry:** `data/trackers/rdtrack-<split>/radarmotr_<prec>/` (`metrics.md`, `eval_run{1..r}.log` recording `weight+buffer memory` in `MB`, `latency_sequence_summary.csv`, and optional `jetson_sequence_summary.csv`).

---

## 2. Evaluate `HyTrack + LearnedSelector` Across Precisions
Run from `RadarMOTR/` to evaluate zero-shot transfer of the `FP32`-trained `LearnedSelector` across all four quantized backends (`selector_use_oof=True` on `val`, `False` on `test`; append `jetson` on Orin Nano):

```bash
mkdir -p data/trackers/rdtrack-val/hytrack_w20_lr_clf_t0p48_mixed

python eval.py with hytrack resnet18 latency \
  split=val \
  window_size=1 \
  precision=mixed \
  selector=learned \
  selector_window_size=20 \
  learned_model_path=../outputs/learned_selector_lr_clf_w20_tau0.joblib \
  selector_threshold=0.48 \
  selector_use_oof=True \
  tracker_dirname=hytrack_w20_lr_clf_t0p48_mixed \
  | tee data/trackers/rdtrack-val/hytrack_w20_lr_clf_t0p48_mixed/eval_run1.log \

  | awk '/^\| Sequence.*HOTA/,/^\| COMBINED/' > data/trackers/rdtrack-val/hytrack_w20_lr_clf_t0p48_mixed/metrics.md
```

**Runtime Behavior (`HyTrack` + Quantized `RadarMOTR`):**
* On every window boundary frame `(frame - 1) % window_size == 0`, `WindowFeatureExtractor` computes unnormalized KF boundary features and `LearnedSelector` predicts $P(\Delta\text{HOTA} > \tau)$ without per-precision retraining.
* Windows routed to `RadarMOTR` execute under the configured `precision` backend (`fp32`, `fp16`, `int8_ptq`, or `mixed`), while easy windows execute on `KFTracker` with bidirectional state synchronization.

**Outputs created (inside `RadarMOTR/`):**
* **Joint Co-Design Predictions & Telemetry:** `data/trackers/rdtrack-<split>/hytrack_w{window_size}_{model_tag}_t{tag}_{prec}/` (`metrics.md`, `eval_run{1..r}.log`, `latency_sequence_summary.csv`, and optional `jetson_sequence_summary.csv`).

---

## 3. Aggregate Summary Table (`.csv`)
When running `./scripts/run_quantization_pipeline.sh`, Step 3 automatically parses `metrics.md`, `eval_run1.log` (`model_mem_mb`), `latency_sequence_summary_run*.csv`, and optional `jetson_sequence_summary_run*.csv` across all 8 configurations and writes the median-aggregated table to `HyTrack/outputs/`.

**Outputs created (inside `HyTrack/outputs/`):**
* **Quantization Summary Table:** `<split>_w{window_size}_quantization.csv` (contains `tracker`, `precision`, `HOTA`, `DetA`, `AssA`, `LocA`, `MOTA`, `MOTP`, `IDF1`, `model_mem_mb`, `mean_latency_ms`, `p95_latency_ms`, and optional `mean_power_w`, `peak_ram_mb`, `energy_per_frame_j`).
