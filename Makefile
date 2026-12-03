.DEFAULT_GOAL := check
.PHONY: setup lint fix types test live check docs

setup:
	uv sync --all-extras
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
	uv run pytest -n auto

live:
	uv run --env-file .env pytest -m live --no-cov

check: lint types test

docs:
	uv run python -m scripts.build_api_docs
