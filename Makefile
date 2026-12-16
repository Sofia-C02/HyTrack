.PHONY: help build-laptop run-laptop build-jetson run-jetson test lint format

help:
	@echo "Available targets:"
	@echo "  make build-laptop   Build x86_64 CUDA 11.8 Docker image"
	@echo "  make run-laptop     Launch x86_64 Docker container"
	@echo "  make build-jetson   Build Jetson Orin Nano Docker image"
	@echo "  make run-jetson     Lock MAXN/clocks and launch Jetson container"
	@echo "  make test           Run pytest suite"
	@echo "  make lint           Run Ruff linter and format check"
	@echo "  make format         Auto-fix Ruff lint issues and format code"

build-laptop:
	docker build -f Dockerfile.laptop -t hytrack:cu118 .

run-laptop:
	docker run --rm -it --gpus all --network host \
		-v "$(CURDIR)":/workspace/HyTrack \
		hytrack:cu118

build-jetson:
	docker build -f Dockerfile.jetson -t hytrack:jetson .

run-jetson:
	sudo nvpmodel -m 0 && sudo jetson_clocks
	docker run --rm -it --runtime nvidia --network host \
		-v /run/jtop.sock:/run/jtop.sock \
		-v "$(CURDIR)":/workspace/HyTrack \
		hytrack:jetson

test:
	pytest

lint:
	ruff check src/ tests/
	ruff format --check src/ tests/

format:
	ruff check src/ tests/ --fix
	ruff format src/ tests/
