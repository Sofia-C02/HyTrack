# HyTrack: Scene-Adaptive Radar Multi-Object Tracking for Real-Time Autonomous Driving

This is my final project for ECE/CS528. It extends RadarMOTR, a transformer neural network based on MOTRv2 that is able to track multiple objects in Range-Doppler maps. The objective of this project is to improve the performance of RadarMOTR through the implementation of a hybrid adaptive tracking approach (`hytrack`) along with model quantization.

## Repository Structure

This project uses RadarMOTR as a Git submodule.

- **Original repository:** [madeit07/RadarMOTR](https://github.com/madeit07/RadarMOTR.git)
- **Main repository:** [HyTrack](https://github.com/Sofia-C02/HyTrack.git)
- **RadarMOTR fork:** [Sofia-C02/RadarMOTR](https://github.com/Sofia-C02/RadarMOTR.git)

## Pipelines and Documentation

- **Oracle Pipeline:** See [`docs/oracle_pipeline.md`](docs/oracle_pipeline.md).
- **Learned Selector Pipeline:** See [`docs/learned_pipeline.md`](docs/learned_pipeline.md).
- **Quantization Pipeline:** See [`docs/quantization_pipeline.md`](docs/quantization_pipeline.md).
- **Jetson Benchmarks:** See [`docs/jetson_benchmarks.md`](docs/jetson_benchmarks.md) for full Orin Nano benchmarking.
- **IEEE Figures:** Generate publication plots via `python -m hytrack.tools.plot_ieee_figures -s val -w 20 -t lr_clf`.

## Setup and Installation Steps

### Prerequisites

- **Hardware:** NVIDIA CUDA-capable GPU (x86_64 workstation or NVIDIA Jetson Orin Nano)
- **x86_64 Linux / WSL2:** Python 3.11, CUDA Toolkit 11.8 (`nvcc`, `cupti`, `nvtx`), GCC/G++ 10 (`< 11` for compiling `MultiScaleDeformableAttention`), and PyTorch 2.1 (`+cu118`)
- **NVIDIA Jetson Orin Nano (ARM64 / JetPack 6):** PyTorch 26.06 (`sm_87`), `MAXN` mode (`sudo nvpmodel -m 0 && sudo jetson_clocks`), `jtop`, and `Dockerfile.jetson`

### 1. Clone the Repository

To clone the repository and initialize its submodules, run:

```bash
git clone --recurse-submodules https://github.com/Sofia-C02/HyTrack.git
cd HyTrack
```

If you already cloned the repository without initializing the submodules, run the following:

```bash
git submodule update --init --recursive
```

### 2. Select the Appropriate RadarMOTR Branch

The RadarMOTR submodule has separate branches for different hardware environments:

| Branch | Environment | Description |
|---|---|---|
| `master` | x86_64 Workstation / Linux | Standard RadarMOTR implementation | 
| `jetson` | NVIDIA Jetson Orin Nano | Includes Jetson-specific modifications |

**x86_64 Workstation / Linux**

Use the standard RadarMOTR implementation:

```bash
cd RadarMOTR
git switch master
cd ..
```

**NVIDIA Jetson Orin Nano**

Switch the RadarMOTR submodule to the Jetson-specific branch:

```bash
cd RadarMOTR
git fetch origin
git switch jetson
git pull origin jetson
cd ..
```

### 3. Build and Launch the Docker Container

Use the provided `Makefile` shortcuts (or run the equivalent `docker` commands directly) to build the hardware-specific image and mount your local repository into `/workspace/HyTrack`:

**x86_64 Workstation / Laptop (`CUDA 11.8`, `sm_75`)**
```bash
make build-laptop
make run-laptop
```

<details>
<summary>Equivalent raw Docker commands</summary>

```bash
docker build -f Dockerfile.laptop -t hytrack:cu118 .

docker run --rm -it --gpus all --network host \
  -v "$(pwd)":/workspace/HyTrack \
  hytrack:cu118
```
</details>

**NVIDIA Jetson Orin Nano (`JetPack 6`, `sm_87`, `jtop` telemetry)**
`make run-jetson` automatically locks power mode (`MAXN`) and clocks on the Jetson host before mounting `/run/jtop.sock` into the container:
```bash
make build-jetson
make run-jetson
```

<details>
<summary>Equivalent raw Docker commands</summary>

```bash
sudo nvpmodel -m 0 && sudo jetson_clocks

docker build -f Dockerfile.jetson -t hytrack:jetson .

docker run --rm -it --runtime nvidia --network host \
  -v /run/jtop.sock:/run/jtop.sock \
  -v "$(pwd)":/workspace/HyTrack \
  hytrack:jetson
```
</details>


### 4. Update the main repository

To retrieve the latest changes to the main research repository, run:

```bash
git pull
```

To restore the RadarMOTR submodule to the exact commit recorded by the main repository, run:

```bash
git submodule update --init --recursive
```

To retrieve the latest RadarMOTR changes for your current hardware branch, run:

```bash
cd RadarMOTR
git pull
cd ..
```

## Development and Git Workflow

The main repository and RadarMOTR submodule are independent Git repositories.

- Changes to research code should be committed in the main repository.
- Changes to RadarMOTR should be committed inside the submodule.
- Hardware-specific modifications should be committed to the corresponding RadarMOTR branch.

When committing changes to the main repository:

```bash
git add .
git commit -m "Describe your changes"
git push origin master
```

When committing changes to RadarMOTR:

```bash
cd RadarMOTR
git add .
git commit -m "Describe your changes"
git push origin <branch>
```

Replace `<branch>` with the appropriate branch name (`master` or `jetson`).

## Testing and Code Quality

The project uses pytest for testing and Ruff for linting and formatting. You can run these via the `Makefile` (`make test`, `make lint`, `make format`) or directly via CLI.

### Install Package and Development Dependencies

From the project root, activate your environment and run:

```bash
pip install -e ".[dev,train,paper]" --no-deps
```

### Run Tests

```bash
make test
# or: pytest
```

### Run Ruff

Check for linting and formatting issues:

```bash
make lint
# or:
# ruff check src/ tests/
# ruff format --check src/ tests/
```

Automatically fix linting issues and format code:

```bash
make format
# or:
# ruff check src/ tests/ --fix
# ruff format src/ tests/
```

