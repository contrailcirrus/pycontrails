# pycontrails automated tasks

SHELL := /bin/bash  # override default /bin/sh
TAG ?= $(shell git describe --tags)

# Put first so that "make" without argument is like "make help".
help:
	echo "See Makefile for recipe list"

.PHONY: help

# Colors
COLOR_YELLOW = \033[0;33m
END_COLOR = \033[0m

# Recipes reads and write ERA5 data to this directory, both locally and in CI
export PYCONTRAILS_CACHE_DIR := $(CURDIR)/.doc-test-cache

# -----------
# Pip / Setup
# -----------

# generic pip install all dependencies
# the latest accf package often doesn't support the latest
# versions of python
pip-install:
	python -m pip install -U pip
	python -m pip install -e ".[complete]"

# development installation
dev-install:
	python -m pip install -U pip
	python -m pip install -e ".[complete]" --group dev --group docs
	pre-commit install

clean: docs-clean
	rm -rf .mypy_cache \
		   .pytest_cache \
		   .ruff_cache \
		   build \
		   dist \
		   pycontrails.egg-info \
		   pycontrails/__pycache__ \
		   pycontrails/data/__pycache__ \
		   pycontrails/datalib/__pycache__ \
		   pycontrails/models/__pycache__ \
		   pycontrails/models/cocip/__pycache__

remove: clean
	pip uninstall pycontrails

# -----------
# Extensions
# -----------

PYCONTRAILS_BADA_DIR = ../pycontrails-bada

dev-pycontrails-bada:
	git -C $(PYCONTRAILS_BADA_DIR) pull || git clone git@github.com:contrailcirrus/pycontrails-bada.git $(PYCONTRAILS_BADA_DIR)
	cd $(PYCONTRAILS_BADA_DIR) && make dev-install

# -----------
# QC, Test
# -----------

lint:
	pre-commit run ruff-lint --all-files
	pre-commit run ruff-format --all-files

format:
	ruff format pycontrails tests docs

# https://taplo.tamasfe.dev/
taplo:
	taplo format pyproject.toml --option indent_string='    '

# https://yamllint.readthedocs.io/en/stable/configuration.html
yamllint:
	yamllint -d "{extends: default, rules: {line-length: {max: 100}}}" .

mypy:
	python -c 'import numpy; assert tuple(int(x) for x in numpy.__version__.split(".", 2)) >= (2, 5, 2), f"numpy >= 2.5.2 required, got {numpy.__version__}"'
	mypy pycontrails

# Check that pytest-socket (dev dependency) is available
ensure-pytest-socket:
	python -c 'import pytest_socket' 2>/dev/null \
	|| ( \
		echo -e "$(COLOR_YELLOW)make pytest requires pytest-socket, which is in the dev extras (make dev-install)$(END_COLOR)"; \
		exit 1)

# Unit tests and module doctests
# tests/unit must be collected with the doctests because conftest.py marks network doctests
PYTEST_TARGETS = tests/unit pycontrails --doctest-modules

pytest: ensure-pytest-socket ensure-era5-cached
	pytest $(PYTEST_TARGETS) --allow-hosts=127.0.0.1,::1

pytest-regenerate-results:
	pytest tests/unit --regenerate-results

pytest-network:
	pytest $(PYTEST_TARGETS) --run-network-tests

pytest-cov:
	pytest \
		-v \
		--cov=pycontrails \
		--cov-report=html:coverage \
		--cov-report=term-missing \
		--durations=10 \
		tests/unit

test: lint mypy pytest nb-test

profile:
	python -m cProfile -o $(script).prof $(script)

# -----------
# Benchmark
# -----------

BENCHMARK_OUTPUT ?= benchmark-results

# Run the CoCiP benchmark with the installed pycontrails and write the summaries to BENCHMARK_OUTPUT
benchmark:
	BENCHMARK_OUTPUT=$(BENCHMARK_OUTPUT) python tests/benchmark/run_benchmark.py

# -----------
# Release
# -----------

changelog:
	git log $(shell git describe --tags --abbrev=0)..HEAD --pretty=format:'- (%h) %s' 

main-test-status:
	curl -s https://api.github.com/repos/contrailcirrus/pycontrails/actions/workflows/test.yaml/runs?branch=main \
		| jq -e -r '.workflow_runs[0].status == "completed" and .workflow_runs[0].conclusion == "success"'

	curl -s https://api.github.com/repos/contrailcirrus/pycontrails/actions/workflows/doctest.yaml/runs?branch=main \
		| jq -e -r '.workflow_runs[0].status == "completed" and .workflow_runs[0].conclusion == "success"'

# ----
# Docs
# ----

DOCS_DIR = docs
DOCS_BUILD_DIR = docs/_build

# Cache common ERA5 data for nb-tests and doctests in DiskCacheStore
# The 2019-01-05 and 2024-01-15 requests match run-cocip-on-flight.ipynb and model-levels.ipynb
# The ACCF requests match docs/integrations/ACCF.ipynb (run in test-external-models.yaml)
ensure-era5-cached:
	python -c 'from pycontrails.datalib.ecmwf import ERA5; \
		from pycontrails import DiskCacheStore; \
		from pycontrails.models.accf import ACCF; \
		from pycontrails.datalib.ecmwf import ERA5ModelLevel; \
		from pycontrails.models.cocip import Cocip; \
		cache = DiskCacheStore(); \
		time = "2022-03-01", "2022-03-01T23"; \
		lev = [300, 250, 200]; \
		met_vars = ["t", "q", "u", "v", "w", "ciwc", "z", "cc"]; \
		rad_vars = ["tsr", "ttr"]; \
		ERA5(time=time, variables=met_vars, pressure_levels=lev, cachestore=cache).download(); \
		ERA5(time=time, variables=rad_vars, cachestore=cache).download(); \
		accf_time = "2022-01-01T12", "2022-01-01T15"; \
		accf_lev = [200, 225, 250]; \
		ERA5(time=accf_time, variables=ACCF.met_variables, pressure_levels=accf_lev, cachestore=cache).download(); \
		ERA5(time=accf_time, variables=ACCF.sur_variables, cachestore=cache).download(); \
		flight_time = "2019-01-05T01", "2019-01-05T15"; \
		flight_lev = [400, 350, 300, 250, 225, 200, 175, 150]; \
		ERA5(time=flight_time, variables=Cocip.met_variables, pressure_levels=flight_lev, cachestore=cache).download(); \
		ERA5(time=flight_time, variables=Cocip.rad_variables, cachestore=cache).download(); \
		ml_time = "2024-01-15T00", "2024-01-15T18"; \
		ml_vars = ["t", "q", "u", "v", "w", "ciwc"]; \
		ml_lev = list(range(170, 400, 10)); \
		ERA5ModelLevel(time=ml_time, variables=ml_vars, pressure_levels=ml_lev, model_levels=list(range(70, 91)), grid=1, cachestore=cache).download(); \
		ERA5(time=ml_time, variables=rad_vars, grid=1, cachestore=cache).download()' \
		|| ( \
		echo -e \
			"$(COLOR_YELLOW)CDS Credentials required to run notebooks and doc tests\n" \
			"See https://py.contrails.org/api/pycontrails.datalib.ecmwf.ERA5.html$(END_COLOR)"; \
		exit 1)

# Cache ERA5 files to GCP for use in Actions
cache-era5-gcp: ensure-era5-cached
	gcloud storage cp -r -n .doc-test-cache/* gs://contrails-301217-unit-test/doc-test-cache/

doc8:
	pre-commit run doc8 --all-files

nb-format-check:
	pre-commit run ruff-format --files docs/**/*.ipynb

nb-clean:
	pre-commit run nb-clean --all-files

nb-clean-check:
	pre-commit run nb-clean --all-files

# Notebooks that download data while they run (skipped by nb-test, run by nb-test-network)
NB_NETWORK = \
	docs/integrations/GoogleForecast.ipynb \
	docs/notebooks/ARCO-ERA5.ipynb \
	docs/notebooks/ARPEGE.ipynb \
	docs/notebooks/GFS.ipynb \
	docs/notebooks/GOES.ipynb \
	docs/notebooks/GRUAN.ipynb \
	docs/notebooks/Himawari.ipynb \
	docs/notebooks/ICON.ipynb \
	docs/notebooks/Landsat.ipynb \
	docs/notebooks/Sentinel.ipynb \
	docs/notebooks/UKMO.ipynb \
	docs/notebooks/airports.ipynb \
	docs/notebooks/model-levels.ipynb \
	docs/notebooks/run-cocip-on-flight.ipynb \
	docs/notebooks/specific-humidity-interpolation.ipynb

# Notebooks for wrappers of external models (test-external-models.yaml)
NB_EXTERNAL = \
	docs/integrations/ACCF.ipynb \
	docs/integrations/APCEMM.ipynb

# Makes sure that all cells can execute without errors
# Add `nbval-skip` cell tag if you want to skip a cell
# Add `nbval-check-output` cell tag if you want to specifically compare cell output
# Run every notebook not in NB_NETWORK or NB_EXTERNAL, with ERA5 data from the cache
nb-test: ensure-era5-cached nb-clean-check nb-format-check nb-check-links
	python -m pytest --nbval-lax \
		$(addprefix --ignore=,$(NB_NETWORK) $(NB_EXTERNAL)) \
		docs/notebooks docs/integrations

# Run every notebook not in NB_EXTERNAL, including NB_NETWORK
nb-test-network: ensure-era5-cached nb-clean-check nb-format-check nb-check-links
	python -m pytest --nbval-lax \
		$(addprefix --ignore=,$(NB_EXTERNAL)) \
		docs/notebooks docs/integrations

# Check for broken links in notebooks
# https://github.com/jupyterlab/pytest-check-links
nb-check-links:
	python -m pytest --check-links \
        --check-links-ignore "https://doi.org/*" \
		--check-links-ignore "https://gmd.copernicus.org/articles/5/543/2012/" \
		--check-links-ignore "https://github.com/contrailcirrus/pycontrails-bada" \
		--check-links-ignore "https://ourairports.com" \
		--check-links-ignore "https://www.ncei.noaa.gov/products/weather-climate-models/global-forecast" \
		docs/notebooks/*.ipynb \
		--check-links-ignore "https://applications.icao.int" \
		--check-links-ignore "https://www.dwd.de" \
		--check-links-ignore "https://api.ecmwf.int"

# Execute all notebooks in docs
# NOTE notebooks from docs/integrations/ manually
# Add `skip-execution` cell tag if you want to skip a cell
# Add `raises-exception` cell tag if you know the cell raises exception
nb-execute: ensure-era5-cached nb-format-check nb-check-links
	jupyter nbconvert --inplace \
		--to notebook \
		--execute \
		docs/notebooks/*.ipynb

	# clean notebooks after execution
	# pre-commit exits non-zero when it modifies files, so ignore the exit code
	-make nb-clean

docs-build: doc8
	sphinx-build -b html $(DOCS_DIR) $(DOCS_BUILD_DIR)/html

docs-clean:
	rm -rf $(DOCS_BUILD_DIR)
	rm -rf $(DOCS_DIR)/api/*

docs-serve: doc8
	sphinx-autobuild \
		--re-ignore .*api\/.* \
		--re-ignore CHANGELOG.md \
		--re-ignore _build\/.* \
		-b html \
		$(DOCS_DIR) $(DOCS_BUILD_DIR)/html

docs-pdf: doc8
	sphinx-build -b latex $(DOCS_DIR) $(DOCS_BUILD_DIR)/latex

	# GIF in notebooks/advection.ipynb kills the pdflatex process
	# If advection notebook changes, this will have to get updated
	rm docs/_build/latex/notebooks_advection_20_0.png

	# this needs to get run twice
	cd $(DOCS_BUILD_DIR)/latex && make
	cd $(DOCS_BUILD_DIR)/latex && make

	echo "PDF exported to $(DOCS_BUILD_DIR)/latex/pycontrails.pdf"
