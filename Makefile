.PHONY: up down test lint format eval migrate

up:
	docker compose up -d --build

down:
	docker compose down

test:
	uv run pytest

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff format .
	uv run ruff check --fix .

eval:
	uv run python evals/run.py

migrate:
	uv run alembic upgrade head
