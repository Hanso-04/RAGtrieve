# RAG Document Chatbot API

A Retrieval-Augmented Generation (RAG) backend that lets you upload a document and ask natural-language questions about it, with answers grounded in the document's actual content rather than the LLM's general knowledge.

## What it does

1. **Upload** a PDF or text file via `POST /upload`
2. The document is split into overlapping chunks and converted into vector embeddings, stored in a **ChromaDB** vector database
3. **Query** the document via `POST /query` — your question is embedded, the most semantically relevant chunks are retrieved, and an LLM generates an answer using only that retrieved context

This is the standard architecture behind tools like "chat with your PDF" and enterprise knowledge-base assistants.

## Tech Stack

- **FastAPI** — REST API framework
- **LangChain** — orchestrates the retrieval + generation pipeline (LCEL)
- **ChromaDB** — vector database for similarity search
- **Google Gemini** — embeddings (`text-embedding-004`) + LLM (`gemini-2.0-flash`), free tier available
- **PyPDF** — PDF text extraction

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env
# edit .env and add your GOOGLE_API_KEY
```

## Web UI

A simple chat interface is included for manual testing/demos — no need to use Swagger or curl.

```bash
uvicorn app.main:app --reload
```

Then open `http://localhost:8000/` in your browser: upload a PDF/TXT file, then ask questions in the chat box. Each answer shows an expandable "source chunks used" panel so you can see exactly which parts of the document the model grounded its answer in.

API docs (Swagger) are still available separately at `http://localhost:8000/docs`.

## API Endpoints

### `POST /upload`
Upload a document. Returns a `collection_name` used to query it.

```bash
curl -X POST http://localhost:8000/upload -F "file=@document.pdf"
```

Response:
```json
{
  "collection_name": "doc_a1b2c3d4e5",
  "filename": "document.pdf",
  "chunks_created": 12,
  "message": "Document processed successfully. Use collection_name to query it."
}
```

### `POST /query`
Ask a question about an uploaded document.

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"collection_name": "doc_a1b2c3d4e5", "question": "What is this document about?"}'
```

Response:
```json
{
  "question": "What is this document about?",
  "answer": "...",
  "sources": [{"content": "...", "page": "0"}]
}
```

## Architecture / How RAG works here

```
Upload:  PDF -> chunk (1000 chars, 200 overlap) -> embed -> store in Chroma
Query:   question -> embed -> similarity search (top-4 chunks) -> 
         inject chunks + question into prompt -> LLM generates grounded answer
```

Project structure mirrors a typical production backend (config / service layers / routes), the same pattern used in the Task Management REST API project, just applied to an AI pipeline instead of CRUD operations.

## Project Structure

```
app/
  config.py       # environment config (API keys, chunk size, model names)
  ingestion.py    # document loading + chunking
  vectorstore.py  # embedding generation + Chroma vector store
  rag_chain.py    # prompt engineering + LLM chain (LCEL)
  schemas.py      # Pydantic request/response models
  main.py         # FastAPI app + routes
```
