# Jetson Orin Nano Benchmarking Guide

This guide covers pre-benchmark hardware verification and the two benchmark suites on the NVIDIA Jetson Orin Nano:

### 1. Benchmark 1 — Scene-Adaptive Routing (`FP32`)
Evaluates dynamic window-level routing between the lightweight `KF` tracker and the heavier `RadarMOTR` Transformer:
- **Standalone Baselines (`KF` vs. `RadarMOTR`):** Establishes the low-compute/lower-association floor (`KF`) and the high-accuracy/high-latency ceiling (`RadarMOTR` in `FP32`).
- **Hybrid Oracle (`HyTrack + OracleSelector`):** Computes the theoretical upper bound of scene-adaptive routing across cost-sensitivity thresholds ($\tau$) and window sizes ($w \in \{5, 10, 20, 30\}$) to select the optimal window length.
- **Hybrid Learned (`HyTrack + LearnedSelector`):** Extracts pre-inference scene features, runs nested Leave-One-Sequence-Out (LOSO) CV in `notebooks/learned_selector.ipynb` to export the Logistic Regression artifact (`lr_clf`), sweeps decision thresholds ($T \in [0.40, 0.60]$) out-of-fold on `val`, and evaluates the locked operating point ($w = 20, T = 0.48$) on held-out `test`.

### 2. Benchmark 2 — Model Quantization & Joint Co-Design (`fp32`, `fp16`, `int8_ptq`, `mixed`)
Evaluates precision scaling on `RadarMOTR` and its joint impact when combined with scene-adaptive routing across `val` and `test`:
- **Quantized Standalone `RadarMOTR`:** Compares `fp32` against `fp16` (AMP), `int8_ptq` (W8A8), and `mixed` precision (INT8 backbone/FFNs + FP16 attention/heads) to measure accuracy retention (`HOTA`, `DetA`, `AssA`, `IDF1`), weight+buffer memory (`MB`), latency, power (`W`), peak RAM (`MB`), and energy per frame (`J/frame`).
- **Joint Co-Design (`HyTrack + LearnedSelector` + Quantized `RadarMOTR`):** Evaluates zero-shot transfer of the `FP32`-trained selector onto each quantized backend to quantify compounding latency, memory, and energy reductions over standalone models.

---

## 0. Pre-Benchmark Setup & Dry-Run Verification

### Lock Power Mode and Clocks (Jetson Host)
Set the Jetson Orin Nano to `MAXN` (mode `0`) and lock GPU/CPU/EMC clocks to eliminate DVFS variance:
```bash
sudo nvpmodel -m 0 && sudo jetson_clocks
```

### Build and Launch the Jetson Container
From the `HyTrack` repository root (note that `make run-jetson` automatically runs `sudo nvpmodel -m 0 && sudo jetson_clocks` before launching the container):
```bash
make build-jetson
make run-jetson
```

<details>
<summary>Equivalent raw Docker commands</summary>

```bash
docker build -f Dockerfile.jetson -t hytrack:jetson .

docker run --rm -it --runtime nvidia --network host \
  -v /run/jtop.sock:/run/jtop.sock \
  -v "$(pwd)":/workspace/HyTrack \
  hytrack:jetson
```
</details>


### Dry-Run Verification (`-r 1`)
Verify CUDA extensions, `jtop` power/RAM logging, and CSV generation on `val` before starting multi-run sweeps:
```bash
cd RadarMOTR
python eval.py with kf latency jetson split=val window_size=1 tracker_dirname=kf_baseline
python eval.py with radarmotr resnet18 latency jetson split=val window_size=1 precision=fp32 tracker_dirname=radarmotr_baseline
cd ..
```
Confirm that `latency_sequence_summary.csv` and `jetson_sequence_summary.csv` exist under `RadarMOTR/data/trackers/rdtrack-val/<tracker_dirname>/`.

---

## 1. Benchmark 1: Scene-Adaptive Routing (`HyTrack` `FP32`)

### Step 1A: Validation Window-Size Ablation & Oracle Upper Bound (`val`, `-r 3`)
Run standalone `KF`, standalone `RadarMOTR (FP32)`, and the `Oracle` Pareto sweep across candidate window sizes $w \in \{5, 10, 20, 30\}$ to select the optimal window size ($w = 20$):
```bash
./scripts/run_oracle_pipeline.sh -w 5 -s val -r 3 --jetson
for w in 10 20 30; do
  ./scripts/run_oracle_pipeline.sh -w "$w" -s val -r 3 --jetson --skip-baselines
done
python -m hytrack.tools.plot_window_ablation -w 5 10 20 30 -s val -n val_window_ablation
```

### Step 1B: Feature Extraction, Selector Training & Artifact Export
Extract the 49 window-boundary features (`outputs/val_w20_features.csv`) using the $w = 20$ deltas generated in Step 1A, then launch Jupyter Notebook to run `notebooks/learned_selector.ipynb` (through `# Export Learned Selector`) to generate the nested LOSO CV diagnostics (class distribution, ROC curves, confusion matrix, offline threshold curve) and export `outputs/learned_selector_lr_clf_w20_tau0.joblib`:
```bash
# 1. Extract window boundary features
cd RadarMOTR
python -m hytrack.features.extract_offline_features \
  -s val \
  -w 20 \
  --deltas ../outputs/val_w20_deltas.csv \
  -o ../outputs/val_w20_features.csv
cd ..

# 2. Launch Jupyter Notebook (inside Docker) to run notebooks/learned_selector.ipynb
jupyter notebook --ip=0.0.0.0 --no-browser --allow-root

# (Optional) Export selector artifact directly via CLI instead of the notebook:
python -m hytrack.selectors.learned_selector \
  -f outputs/val_w20_features.csv \
  -o outputs/learned_selector_lr_clf_w20_tau0.joblib \
  --tau 0.0 \
  --seed 42
```

### Step 1C: Validation Learned Selector Threshold Sweep (`val`, `-r 3`)
Using the exported selector (`outputs/learned_selector_lr_clf_w20_tau0.joblib`), sweep probability thresholds $T \in [0.40, 0.60]$ out-of-fold (`selector_use_oof=True`) on `val` to select the optimal operating threshold ($T = 0.48$):
```bash
./scripts/run_learned_sweep.sh -w 20 -s val -r 3 --jetson
```

### Step 1D: Held-Out Test Evaluation (`test`, `-r 3`)
Evaluate standalone `KF`, standalone `RadarMOTR (FP32)`, `Oracle` ($w = 20$), and `LearnedSelector` ($w = 20$, locked $T = 0.48$, `selector_use_oof=False`) on `test` with zero leakage:
```bash
./scripts/run_oracle_pipeline.sh -w 20 -s test -r 3 --jetson
./scripts/run_learned_sweep.sh -w 20 -s test -T 0.48 -r 3 --jetson
```

---

## 2. Benchmark 2: Model Quantization & Joint `HyTrack + Quantization`

Evaluates all four precision modes (`fp32`, `fp16`, `int8_ptq`, `mixed`) across **standalone `RadarMOTR`** and **`HyTrack + LearnedSelector`** ($w = 20$, $T = 0.48$) for 3 timed runs each, recording model weight+buffer size (`MB`), accuracy, latency, power, peak RAM, and energy per frame. Note that the `FP32`-trained selector transfers zero-shot across all quantized backends without per-precision retraining. See `docs/quantization_pipeline.md` for full CLI options.

### Step 2A: Validation Split (`val`, `-r 3`)
```bash
./scripts/run_quantization_pipeline.sh -w 20 -s val -T 0.48 -r 3 --jetson
```

### Step 2B: Held-Out Test Split (`test`, `-r 3`)
```bash
./scripts/run_quantization_pipeline.sh -w 20 -s test -T 0.48 -r 3 --jetson
```

---

## 3. Summary of Generated Paper Artifacts (`outputs/`)

| File | Benchmark | Description |
| --- | --- | --- |
| `<split>_baselines.csv` | Benchmark 1 | Standalone `KF` and `RadarMOTR (FP32)` accuracy, latency, power, RAM, and `J/frame` |
| `<split>_w20_oracle_curve.csv` | Benchmark 1 | End-to-end Oracle sweep across $\tau \in \{-\infty, -10, -5, 0, 2, 5, 10, 20, +\infty\}$ |
| `val_window_ablation.png` | Benchmark 1 | Multi-window Oracle Pareto frontier ($w \in \{5, 10, 20, 30\}$) |
| `val_w20_features.csv` | Benchmark 1 | Extracted window boundary features (49 features + target deltas) |
| `learned_selector_lr_clf_w20_tau0.joblib` | Benchmark 1 | Trained Logistic Regression selector artifact (OOF + full models) |
| `val_w20_lr_clf_sweep.csv` / `_tradeoff.png` | Benchmark 1 | Validation threshold sweep ($T \in [0.40, 0.60]$) and online tradeoff curve |
| `test_w20_lr_clf_t0p48.csv` / `_tradeoff.png` | Benchmark 1 | Held-out test evaluation (`FP32`) at locked threshold $T = 0.48$ |
| `<split>_w20_quantization.csv` | Benchmark 2 | Standalone & `HyTrack` metrics across `fp32`, `fp16`, `int8_ptq`, and `mixed` (including `model_mem_mb`) |
