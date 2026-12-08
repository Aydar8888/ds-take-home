UV ?= $(if $(wildcard .venv/bin/uv),.venv/bin/uv,uv)
BIN := .venv/bin
export UV_CACHE_DIR ?= $(CURDIR)/artifacts/uv-cache

.PHONY: setup dirs lint format test check hooks train evaluate predict solution

setup: dirs
	$(UV) sync --locked

dirs:
	mkdir -p data/raw data/interim data/processed artifacts/models artifacts/predictions artifacts/logs submissions

lint:
	$(BIN)/ruff check src scripts tests notebooks
	$(BIN)/ruff format --check src scripts tests notebooks

format:
	$(BIN)/ruff format src scripts tests notebooks

test:
	$(BIN)/python -m pytest -q

check: lint test

hooks:
	@if command -v pre-commit >/dev/null; then \
		pre-commit install; \
	else \
		hook="$$(git rev-parse --git-path hooks/pre-commit)" || exit 1; \
		if test -e "$$hook"; then echo "Hook already exists: $$hook"; exit 1; fi; \
		printf '%s\n' '#!/bin/sh' 'exec make check' > "$$hook" && chmod +x "$$hook"; \
	fi

train evaluate predict:
	$(BIN)/python scripts/$@.py $(ARGS)

solution:
	$(BIN)/python scripts/run_solution.py $(ARGS)
