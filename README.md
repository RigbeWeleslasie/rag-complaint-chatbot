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
python src/data_preprocessing.py
python src/embedding_pipeline.py
export ANTHROPIC_API_KEY="your-key"
python app.py
