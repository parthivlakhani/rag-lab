from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, EmailStr, Field


class UserCreate(BaseModel):
    email: EmailStr
    password: str = Field(min_length=6, max_length=128)


class UserLogin(BaseModel):
    email: EmailStr
    password: str


class UserOut(BaseModel):
    id: int
    email: EmailStr
    created_at: datetime

    class Config:
        from_attributes = True


class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"


class ApiKeyCreate(BaseModel):
    provider: str
    label: str = "default"
    api_key: str


class ApiKeyOut(BaseModel):
    id: int
    provider: str
    label: str
    masked_key: str
    created_at: datetime


class DataSourceFileOut(BaseModel):
    id: int
    filename: str
    file_type: str
    size_bytes: int
    created_at: datetime

    class Config:
        from_attributes = True


class DataSourceOut(BaseModel):
    id: int
    name: str
    status: str
    file_count: int
    total_size_bytes: int
    files: list[DataSourceFileOut] = []
    created_at: datetime

    class Config:
        from_attributes = True


class PipelineCreate(BaseModel):
    name: str
    pipeline_type: str
    data_source_ids: list[int]
    llm_provider: str
    llm_model: str
    embedding_provider: str
    embedding_model: str
    config: dict[str, Any] = {}


class PipelineOut(BaseModel):
    id: int
    name: str
    pipeline_type: str
    data_source_ids: list[int]
    llm_provider: str
    llm_model: str
    embedding_provider: str
    embedding_model: str
    config: dict
    status: str
    error_message: Optional[str]
    created_at: datetime

    class Config:
        from_attributes = True


class ChatRequest(BaseModel):
    question: str


class ChatMessageOut(BaseModel):
    id: int
    role: str
    content: str
    sources: Optional[list] = None
    trace: Optional[list] = None
    created_at: datetime

    class Config:
        from_attributes = True
