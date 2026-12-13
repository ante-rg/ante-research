#################################################################################
# GLOBALS                                                                       #
#################################################################################

MODULE_NAME = ante
LINTED_DIRS = $(MODULE_NAME) notebooks scripts tests

#################################################################################
# COMMANDS                                                                      #
#################################################################################

## Create .venv (if missing) and install the locked dependencies
.PHONY: requirements
requirements:
	uv sync --locked

## Re-lock dependencies after editing pyproject.toml by hand
.PHONY: lock
lock:
	uv lock

## Delete all __pycache__ directories
.PHONY: clean
clean:
	uv run --no-project python -c "import pathlib, shutil; [shutil.rmtree(p) for p in list(pathlib.Path().rglob('__pycache__')) if '.venv' not in p.parts]"

## Lint using ruff
.PHONY: lint
lint:
	uv run ruff format --check $(LINTED_DIRS)
	uv run ruff check $(LINTED_DIRS)

## Format source code with ruff
.PHONY: format
format:
	uv run ruff check --fix $(LINTED_DIRS)
	uv run ruff format $(LINTED_DIRS)

## Run tests
.PHONY: test
test:
	uv run python -m pytest tests

#################################################################################
# PROJECT RULES                                                                 #
#################################################################################

## Make dataset
.PHONY: data
data:
	uv run python -m $(MODULE_NAME).dataset

## Generate features
.PHONY: features
features:
	uv run python -m $(MODULE_NAME).features

## Train models
.PHONY: train
train:
	uv run python -m $(MODULE_NAME).modeling.train

## Run model inference
.PHONY: predict
predict:
	uv run python -m $(MODULE_NAME).modeling.predict

## Build weekly snapshot tables for all partitions
.PHONY: snapshots
snapshots:
	uv run python -m $(MODULE_NAME).snapshots build

## Training cohort flow (counts only)
.PHONY: cohort_flow
cohort_flow:
	uv run python -m $(MODULE_NAME).snapshots flow --partition train

#################################################################################
# Self Documenting Commands                                                     #
#################################################################################

.DEFAULT_GOAL := help

## Show available commands
.PHONY: help
help:
	@uv run --no-project python -c "import re; [print(f'{t:<20}{d}') for d, t in re.findall(r'^## (.*)\n(?:\.PHONY: .*\n)?([\w-]+):', open('$(firstword $(MAKEFILE_LIST))').read(), re.M)]"
