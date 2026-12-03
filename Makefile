.PHONY: install test lint typecheck

install:
	uv sync

test:
	uv run pytest -q

lint:
	uv run ruff check .

typecheck:
	uv run mypy src
