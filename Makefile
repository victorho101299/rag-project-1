.PHONY: install ingest eval api ui test lint

install:
	uv sync

ingest:
	uv run python -m src.ingest

eval:
	uv run python -m eval.evaluate

api:
	uv run uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload

ui:
	uv run streamlit run app.py --server.port 8501

test:
	uv run pytest -v

lint:
	uv run ruff check src eval tests app.py
