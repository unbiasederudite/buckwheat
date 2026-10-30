.DEFAULT_GOAL := check
.PHONY: setup lint fix types test check

setup:
	uv sync
	uv run pre-commit install

lint:
	uv run ruff check
	uv run ruff format --check

fix:
	uv run ruff check --fix
	uv run ruff format

types:
	uv run mypy

test:
	uv run pytest

check: lint types test
