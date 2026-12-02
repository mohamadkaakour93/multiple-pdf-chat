# Conversational Multi-PDF RAG Chatbot

A conversational Retrieval-Augmented Generation (RAG)
application that allows users to ask questions about
multiple PDF documents and receive context-based answers
with traceable sources.

This personal project was developed to gain practical
experience with generative AI, semantic search, vector
embeddings and conversational RAG architectures.

## Features

- Multiple PDF document processing
- Text extraction and chunking
- Local embeddings using FastEmbed
- Vector indexing and semantic search with FAISS
- Answer generation using Gemini API
- Conversation history
- History-aware query reformulation
- Source citations with document names and page numbers
- Retrieval distance scores
- Experimental similarity threshold
- Exception handling
- Interactive Streamlit interface

## Architecture

### Document indexing

PDF documents
→ Text extraction with PyPDF
→ Text chunking with metadata
→ FastEmbed embeddings
→ FAISS vector index

### Conversational retrieval

User question + conversation history
→ Query reformulation with Gemini
→ Semantic search with FAISS
→ Distance-based filtering
→ Context-enriched prompt
→ Gemini answer generation
→ Answer with source citations

## Technologies

| Technology            | Purpose                    |
| --------------------- | -------------------------- |
| Python 3.12           | Programming language       |
| Streamlit             | User interface             |
| PyPDF                 | PDF text extraction        |
| LangChain             | RAG orchestration          |
| FastEmbed             | Local text embeddings      |
| FAISS                 | Vector indexing and search |
| Gemini 3.5 Flash-Lite | Language model             |
| python-dotenv         | Environment configuration  |

## Installation

Clone the repository:

```bash
git clone https://github.com/mohamadkaakour93/multiple-pdf-chat.git
cd multiple-pdf-chat
```

Create and activate a virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create a `.env` file containing your Google API key:

```env
GOOGLE_API_KEY=your_api_key
```

A Gemini API key can be obtained from Google AI Studio.

Run the application:

```bash
streamlit run app.py
```

## Retrieval Configuration

- Chunk size: 1000 characters
- Chunk overlap: 200 characters
- Top-k retrieval: 4 documents
- Maximum FAISS distance score: 0.65
- Conversation context: last 6 messages

The distance threshold was selected experimentally
using a small set of relevant and irrelevant questions.

## Limitations

- PDF documents must contain extractable text.
- Scanned PDFs require OCR, which is not implemented.
- Conversation history is stored in the Streamlit session.
- The vector index is not persisted between sessions.
- Answer generation requires internet access and
  depends on Gemini API availability and quotas.
- Retrieved document excerpts are sent to the Gemini API.
- Source citations and generated answers may contain errors.
- The retrieval threshold requires broader evaluation.

## Learning Objectives

This project was built to understand the complete RAG
pipeline, from document ingestion and vectorization
to conversational retrieval and answer generation.

It also explores practical challenges such as limited
hardware resources, retrieval relevance, grounding,
source traceability and API error handling.
