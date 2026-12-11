ARGS ?= search "How much is the home office allowance?"
.PHONY: install run debug clean lint test
install:
	uv sync --locked
run:
	uv run python -m src $(ARGS)
debug:
	uv run python -m pdb -m src $(ARGS)
test:
	uv run pytest -q
lint:
	uv run flake8 .
	uv run mypy . --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs
clean:
	rm -rf .mypy_cache .pytest_cache src/__pycache__ tests/__pycache__
