"""
Centralized configuration loaded from environment variables.
Keeps API keys and tunable parameters out of source code.
"""
import os
from dotenv import load_dotenv

load_dotenv()

class Settings:
    GOOGLE_API_KEY: str = os.getenv("GOOGLE_API_KEY", "")

    # Chunking parameters - tuned for general documents (resumes, reports, manuals)
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 200

    # Retrieval parameters
    TOP_K_RESULTS: int = 4

    # Models (Google Gemini - free tier available, no credit card required)
    EMBEDDING_MODEL: str = "models/gemini-embedding-001"
    LLM_MODEL: str = "gemini-2.5-flash-lite"
    LLM_TEMPERATURE: float = 0.2

    # Storage
    VECTORSTORE_DIR: str = "vectorstore"
    UPLOAD_DIR: str = "data/uploads"

settings = Settings()
