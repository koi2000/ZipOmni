# ZipOmni Makefile: verification, benchmarks, figures, and paper build
PYTHON ?= /data/koi/h3/venv/bin/python
PLOT_PYTHON ?= /usr/bin/python3
GPU_LOCK ?= /tmp/zipomni_gpu.lock

.PHONY: help test test-power test-adapter bench-power bench-wan bench-omni numbers figures paper audit clean

help:
	@echo "ZipOmni: Unified Zip-Native, Power-Aware, Pipeline-Parallel Omni Serving"
	@echo "  make test         - Run kernel & runtime parity + microbenchmark suite"
	@echo "  make test-power   - Run ZipPower governor & roofline unit tests"
	@echo "  make test-adapter - Run Qwen-Omni adapter sequential vs streaming parity test"
	@echo "  make bench-power  - Run Exp P1-P4 GPU downclocking & Freq-Balanced PP characterization"
	@echo "  make bench-wan    - Run Wan2.1-T2V-1.3B BF16 vs ZipOmni Video-DiT benchmark"
	@echo "  make bench-omni   - Run full multi-model Qwen2.5-Omni & Qwen3-Omni-30B-A3B suite"
	@echo "  make numbers      - Regenerate paper/generated/numbers.tex from results/*.json"
	@echo "  make figures      - Generate all vector PDF figures (figures/fig1..fig8.pdf)"
	@echo "  make paper        - Build camera-ready paper/main.pdf via pdflatex + bibtex"
	@echo "  make audit        - Verify code syntax, results provenance, and zero ?? in paper"

test:
	flock $(GPU_LOCK) $(PYTHON) tests/test_kernels_and_runtime.py

test-power:
	flock $(GPU_LOCK) $(PYTHON) -m pytest tests/test_power_governor.py -v

test-adapter:
	flock $(GPU_LOCK) $(PYTHON) tests/test_qwen_omni_adapter.py --model Qwen2.5-Omni-3B --placements single

bench-power:
	flock $(GPU_LOCK) $(PYTHON) benchmarks/bench_power_throttling.py p1
	flock $(GPU_LOCK) $(PYTHON) benchmarks/bench_power_throttling.py p2
	flock $(GPU_LOCK) $(PYTHON) benchmarks/bench_power_throttling.py p3
	flock $(GPU_LOCK) $(PYTHON) benchmarks/bench_power_throttling.py p4
	$(PYTHON) benchmarks/bench_power_throttling.py merge

bench-wan:
	flock $(GPU_LOCK) $(PYTHON) benchmarks/bench_wan_dit.py --mode bf16
	flock $(GPU_LOCK) $(PYTHON) benchmarks/bench_wan_dit.py --mode zipomni

numbers:
	$(PYTHON) scripts/generate_paper_numbers.py

figures:
	$(PLOT_PYTHON) figures/make_figures.py

paper: numbers
	cd paper && pdflatex -interaction=nonstopmode main.tex && bibtex main && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex

audit:
	$(PYTHON) scripts/audit_repo.py --strict-paper

clean:
	find . -name "__pycache__" -type d -prune -exec rm -rf {} +
	find . -name "*.pyc" -delete
