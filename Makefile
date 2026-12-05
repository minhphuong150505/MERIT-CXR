PYTHON ?= python3
PYTEST ?= $(PYTHON) -m pytest
RUFF ?= ruff

.PHONY: help install lint format test test-unit test-integration test-regression test-smoke privacy-check check

help:
	@echo "MERIT-CXR developer targets:"
	@echo "  make install          Install merit-cxr in editable mode"
	@echo "  make lint             Run Ruff lint checks"
	@echo "  make format           Format managed Python code with Ruff"
	@echo "  make test             Run full CPU pytest suite"
	@echo "  make test-unit        Run unit tests under tests/unit/"
	@echo "  make test-integration Run integration tests under tests/integration/"
	@echo "  make test-regression  Run research invariant regression tests under tests/regression/"
	@echo "  make test-smoke       Run CLI and import smoke tests under tests/smoke/"
	@echo "  make privacy-check    Verify no notebook or MIMIC-CXR privacy leaks"
	@echo "  make check            Run lint + privacy-check + full CPU test suite"

install:
	$(PYTHON) -m pip install --no-deps --no-build-isolation -e .

lint:
	$(RUFF) check .

format:
	$(RUFF) format src/ tests/

test:
	CUDA_VISIBLE_DEVICES="" $(PYTEST) tests/ -q

test-unit:
	CUDA_VISIBLE_DEVICES="" $(PYTEST) tests/unit/ -q

test-integration:
	CUDA_VISIBLE_DEVICES="" $(PYTEST) tests/integration/ -q

test-regression:
	CUDA_VISIBLE_DEVICES="" $(PYTEST) tests/regression/ -q

test-smoke:
	CUDA_VISIBLE_DEVICES="" $(PYTEST) tests/smoke/ -q

privacy-check:
	$(PYTHON) scripts/check_notebook_privacy.py --all-tracked

check: lint privacy-check test
