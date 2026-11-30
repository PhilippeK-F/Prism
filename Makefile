.PHONY: install up up-llm down seed run status test test-all worker notebook clean

install:
	python -m pip install -e ".[dev]"

up:                       # Postgres + Redis (OpenAI)
	docker compose up -d

up-llm:                   # + Ollama local
	docker compose --profile llm up -d

down:
	docker compose down

seed:
	python -m prism.cli seed --rows 100

run:
	python -m prism.cli run --batch-size 25 --concurrency 8

status:
	python -m prism.cli status

test:                     # unit-only (sans Postgres/Redis)
	pytest -m "not integration"

test-all:                 # avec intégration (infra requise)
	pytest

worker:
	python -m prism.cli worker

notebook:
	python -m jupyter lab scripts/demo_notebook.ipynb

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache **/__pycache__