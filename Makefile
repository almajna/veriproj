.PHONY: dev install test samples benchmark-dry benchmark-3 benchmark-full

PYTHON ?= python3.12
VENV := backend/.venv

install:
	$(PYTHON) -m venv $(VENV)
	$(VENV)/bin/pip install -r backend/requirements.txt
	npm --prefix frontend install

samples:
	$(VENV)/bin/python backend/benchmarks/download_samples.py

dev:
	@echo "Starting VERITAS-LOOP Backend (http://127.0.0.1:8000) and Frontend HUD (http://localhost:3000)..."
	@trap 'kill 0' INT TERM EXIT; \
		$(VENV)/bin/uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000 --reload & \
		npm --prefix frontend run dev & \
		wait

test:
	$(VENV)/bin/pytest -v backend/tests --rootdir=backend

benchmark-dry:
	$(VENV)/bin/python backend/benchmarks/run_ablation.py --dry-run

benchmark-3:
	$(VENV)/bin/python -m benchmarks.run_ablation --clips 3 --concurrency 1

benchmark-full:
	$(VENV)/bin/python -m benchmarks.run_ablation --clips 6 --concurrency 1
