"""
Pydantic schemas for request/response validation.
Equivalent to the DTOs/validation layer you used in your Node.js API.
"""
from pydantic import BaseModel, Field
from typing import List, Optional


class UploadResponse(BaseModel):
    collection_name: str
    filename: str
    chunks_created: int
    message: str


class QueryRequest(BaseModel):
    collection_name: str = Field(..., description="ID returned from /upload")
    question: str = Field(..., min_length=1, description="Question to ask the document")


class SourceChunk(BaseModel):
    content: str
    page: str


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: List[SourceChunk]


class ErrorResponse(BaseModel):
    detail: str
