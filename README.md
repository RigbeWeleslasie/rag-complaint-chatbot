# CrediTrust Complaint Intelligence RAG Chatbot

A RAG-powered customer complaint analysis system for CrediTrust Financial.

## Project Structure
- src/data_preprocessing.py - Task 1: EDA and cleaning
- src/embedding_pipeline.py - Task 2: Chunking and indexing
- src/rag_pipeline.py - Task 3: RAG core logic
- app.py - Task 4: Gradio chat interface
- notebooks/ - EDA and embedding notebooks
- tests/ - Unit tests

## Setup
pip install -r requirements.txt

## Usage
python -m src.data_preprocessing      # Task 1: writes data/processed/filtered_complaints.csv
python -m src.embedding_pipeline      # Task 2: builds vector_store/chroma/ (not committed - see below)
python -m src.evaluate_rag            # Task 3: writes data/processed/rag_evaluation.md
python app.py                         # Task 4: Gradio UI at http://localhost:7860

By default the RAG generator runs fully offline on CPU with `google/flan-t5-base`
(no API key needed). To use Claude/Anthropic instead, pass `llm_backend="anthropic"` when
constructing `RAGPipeline` and set `ANTHROPIC_API_KEY`.

## Vector store

`vector_store/chroma/` is not committed to git — `chroma.sqlite3` alone exceeds GitHub's
100MB single-file push limit. Regenerate it locally with `python -m src.embedding_pipeline`
(takes a few minutes on CPU).

## Report

See [docs/report.pdf](docs/report.pdf) for the full write-up: EDA findings,
sampling/chunking/embedding decisions, RAG evaluation table, and UI screenshots.
