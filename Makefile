.PHONY: setup lint test data baselines tables check

setup:  ## install locked dependencies and the git hooks
	uv sync --frozen
	uv run pre-commit install

lint:
	uv run ruff check
	uv run ruff format --check
	uv run mypy

test:
	uv run pytest

data:  ## download every dataset at its pinned commit (checksummed)
	uv run tashkeel data download

baselines:  ## data stats, train/test overlap, R0 and R1, then the README tables
	uv run tashkeel data stats
	uv run tashkeel data dedupe
	uv run tashkeel baseline r0
	uv run tashkeel baseline r1
	uv run tashkeel tables

tables:
	uv run tashkeel tables

check: lint test
	uv run tashkeel tables --check
