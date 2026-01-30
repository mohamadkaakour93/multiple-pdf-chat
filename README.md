# Multiple PDF Chat (RAG)

A lightweight Retrieval-Augmented Generation (RAG) project that allows querying multiple PDFs.

## Features
- Multi-PDF upload
- Text chunking
- FastEmbed embeddings (local, free)
- FAISS vector search
- Streamlit UI
- Retrieval-only mode (no LLM) for low-RAM environments

## Tech Stack
- Python
- Streamlit
- LangChain
- FastEmbed
- FAISS

## Why no LLM?
Local LLMs require several GB of RAM. On constrained machines, the project runs in retrieval-only mode.
The architecture allows easy integration of a conversational LLM when resources are available.

## Run
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python -m streamlit run app.py
