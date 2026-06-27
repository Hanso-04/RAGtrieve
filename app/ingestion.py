"""
Ingestion service: handles loading documents and splitting them into
retrieval-friendly chunks.

This is the 'data preprocessing' stage of the RAG pipeline - directly
maps to the JD's 'support data preprocessing' requirement.
"""
import os
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from app.config import settings


def load_document(file_path: str):
    """
    Loads a document based on its file extension.
    Supports PDF and plain text for now - easy to extend with
    Docx2txtLoader, CSVLoader, etc. for other formats.
    """
    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".pdf":
        loader = PyPDFLoader(file_path)
    elif ext == ".txt":
        loader = TextLoader(file_path)
    else:
        raise ValueError(f"Unsupported file type: {ext}")

    return loader.load()


def split_documents(documents):
    """
    Splits documents into overlapping chunks.

    Overlap matters: if a sentence/answer spans a chunk boundary,
    overlap ensures the relevant context isn't cut in half and lost
    during retrieval.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(documents)


def process_file(file_path: str):
    """End-to-end: load raw file -> chunked documents ready for embedding."""
    raw_docs = load_document(file_path)
    chunks = split_documents(raw_docs)
    return chunks
