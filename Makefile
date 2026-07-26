# Common tasks. Run `make help` for the list.
.DEFAULT_GOAL := help
PYTHON ?= python

.PHONY: help setup test lint format run run-fast data clean

help:  ## Show the available targets
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-10s\033[0m %s\n", $$1, $$2}'

setup:  ## Install runtime and development dependencies
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install -r requirements-dev.txt

test:  ## Run the test suite
	$(PYTHON) -m pytest

lint:  ## Check formatting and lint rules
	$(PYTHON) -m ruff check .

format:  ## Apply the safe automatic lint fixes
	$(PYTHON) -m ruff check --fix .

run:  ## Reproduce the full analysis, figures and metrics
	$(PYTHON) run.py

run-fast:  ## Reproduce the analysis without the hyperparameter search
	$(PYTHON) run.py --skip-tuning

data:  ## Rebuild the committed raw CSVs from the ONS website
	$(PYTHON) data/raw/build_raw_csv.py
	$(PYTHON) data/raw/build_exog_csv.py

clean:  ## Remove generated outputs and caches
	rm -rf outputs/figures outputs/metrics data/processed
	rm -rf .pytest_cache .ruff_cache
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
