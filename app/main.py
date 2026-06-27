"""
FastAPI application entrypoint.

Exposes a REST API for a Retrieval-Augmented Generation (RAG) chatbot:
  POST /upload  -> ingest a document, chunk it, embed it into a vector store
  POST /query   -> ask a natural-language question, get an answer grounded
                   in the uploaded document via semantic retrieval + LLM

This satisfies the JD's core asks: Generative AI, NLP, chatbots, REST APIs,
backend services, and prompt engineering - all in one coherent pipeline.
"""
import os
import uuid
import shutil
import logging

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from app.config import settings
from app.ingestion import process_file
from app.vectorstore import build_vectorstore
from app.rag_chain import answer_question
from app.schemas import UploadResponse, QueryRequest, QueryResponse, SourceChunk

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("rag-chatbot")

app = FastAPI(
    title="RAG Document Chatbot API",
    description="Upload a document and ask questions about it using Retrieval-Augmented Generation.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
os.makedirs(settings.VECTORSTORE_DIR, exist_ok=True)

STATIC_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "static")


@app.get("/")
def serve_ui():
    """Serves the chat UI for manual testing/demo purposes."""
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/health")
def health_check():
    return {"status": "ok", "service": "RAG Document Chatbot API"}


@app.post("/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)):
    """
    Accepts a PDF/TXT file, saves it, chunks it, and builds a vector
    store collection for it. Returns a collection_name to use in /query.
    """
    allowed_extensions = {".pdf", ".txt"}
    ext = os.path.splitext(file.filename)[1].lower()

    if ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {allowed_extensions}",
        )

    # Unique collection name so concurrent uploads don't collide
    collection_name = f"doc_{uuid.uuid4().hex[:10]}"
    file_path = os.path.join(settings.UPLOAD_DIR, f"{collection_name}{ext}")

    try:
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        chunks = process_file(file_path)

        if not chunks:
            raise HTTPException(status_code=400, detail="No extractable text found in document.")

        build_vectorstore(chunks, collection_name)

        logger.info(f"Ingested '{file.filename}' -> collection '{collection_name}' ({len(chunks)} chunks)")

        return UploadResponse(
            collection_name=collection_name,
            filename=file.filename,
            chunks_created=len(chunks),
            message="Document processed successfully. Use collection_name to query it.",
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Ingestion failed: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to process document: {str(e)}")


@app.post("/query", response_model=QueryResponse)
async def query_document(request: QueryRequest):
    """
    Answers a question using RAG: retrieves relevant chunks from the
    specified document's vector store, then generates a grounded answer.
    """
    try:
        result = answer_question(request.collection_name, request.question)

        return QueryResponse(
            question=request.question,
            answer=result["answer"],
            sources=[SourceChunk(**s) for s in result["sources"]],
        )

    except Exception as e:
        logger.error(f"Query failed: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to answer question: {str(e)}")
