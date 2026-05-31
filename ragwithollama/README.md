
# RAG Chatbot with Ollama

## Features
- PDF document ingestion
- ChromaDB vector storage
- HuggingFace embeddings
- Ollama local LLM integration
- Streamlit web interface

## Recommended Environment
- Python 3.11 or 3.12
- Ollama installed
- Model: llama3.2

## Installation

```bash
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

## Download Model

```bash
ollama pull llama3.2
```

## Build Vector Database

```bash
python ingest.py
```

## Run Application

```bash
streamlit run app.py
```

Open:
http://localhost:8501

## Project Structure

- app.py - Streamlit UI
- ingest.py - PDF ingestion and embeddings
- rag_pipeline.py - Retrieval and generation pipeline
- data/ - PDF documents
- chroma_db/ - Vector database
