# © 2024 Charan-place. All Rights Reserved.

.PHONY: install dev run docker-build docker-up docker-down lint format test clean

install:
	pip install --upgrade pip
	pip install -r requirements.txt

dev:
	RELOAD=true uvicorn main:app --reload --host 0.0.0.0 --port 8000

run:
	RELOAD=false uvicorn main:app --host 0.0.0.0 --port 8000 --workers 2

docker-build:
	docker build -t custom-bot:latest .

docker-up:
	docker compose up -d --build

docker-down:
	docker compose down

lint:
	ruff check app/ main.py
	mypy app/ main.py --ignore-missing-imports

format:
	ruff format app/ main.py

test:
	pytest tests/ -v --tb=short

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage
