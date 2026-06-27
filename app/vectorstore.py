"""
Vector store service: handles embedding generation and similarity search
using ChromaDB as the vector database.

This is the core 'NLP + database' layer of the system - text is converted
into high-dimensional vectors (embeddings) that capture semantic meaning,
so retrieval works on meaning rather than exact keyword match.
"""
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma
from app.config import settings

embedding_model = GoogleGenerativeAIEmbeddings(
    model=settings.EMBEDDING_MODEL,
    google_api_key=settings.GOOGLE_API_KEY,
)


def build_vectorstore(chunks, collection_name: str):
    """
    Embeds chunks and persists them into a Chroma collection on disk.
    Each document upload gets its own collection so multiple documents
    can be queried independently without their context bleeding together.
    """
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        collection_name=collection_name,
        persist_directory=settings.VECTORSTORE_DIR,
    )
    return vectorstore


def load_vectorstore(collection_name: str):
    """Reconnects to an existing persisted Chroma collection."""
    return Chroma(
        collection_name=collection_name,
        embedding_function=embedding_model,
        persist_directory=settings.VECTORSTORE_DIR,
    )


def get_retriever(collection_name: str, k: int = None):
    """
    Returns a retriever object that performs similarity search:
    given a query, finds the k most semantically similar chunks.
    """
    vectorstore = load_vectorstore(collection_name)
    return vectorstore.as_retriever(
        search_kwargs={"k": k or settings.TOP_K_RESULTS}
    )
