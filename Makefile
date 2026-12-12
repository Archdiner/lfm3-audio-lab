.PHONY: sync verify lint typecheck imports test

UV ?= uv

sync:
	$(UV) sync --all-groups

lint:
	$(UV) run ruff check .
	$(UV) run ruff format --check .

typecheck:
	$(UV) run mypy --strict src/ tests/

imports:
	$(UV) run lint-imports

test:
	$(UV) run pytest -q

verify: lint typecheck imports test
