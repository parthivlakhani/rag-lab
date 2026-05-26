from __future__ import annotations

from typing import Optional

from sqlalchemy.orm import Session

from ..config import get_settings
from ..crypto import decrypt_str
from ..models import ApiKey


def get_user_api_key(db: Session, user_id: int, provider: str) -> Optional[str]:
    row = (
        db.query(ApiKey)
        .filter(ApiKey.user_id == user_id, ApiKey.provider == provider)
        .order_by(ApiKey.id.desc())
        .first()
    )
    if not row:
        return None
    return decrypt_str(row.encrypted_key)


# ---------------- Embeddings ----------------

class EmbeddingProvider:
    def embed(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError


class OpenAIEmbeddings(EmbeddingProvider):
    def __init__(self, api_key: str, model: str = "text-embedding-3-small"):
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key)
        self.model = model

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        resp = self.client.embeddings.create(model=self.model, input=texts)
        return [d.embedding for d in resp.data]


class GeminiEmbeddings(EmbeddingProvider):
    def __init__(self, api_key: str, model: str = "text-embedding-004"):
        import google.generativeai as genai

        genai.configure(api_key=api_key)
        self.genai = genai
        self.model = model if model.startswith("models/") else f"models/{model}"

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for t in texts:
            r = self.genai.embed_content(model=self.model, content=t)
            out.append(r["embedding"])
        return out


class OpenRouterEmbeddings(EmbeddingProvider):
    """OpenRouter exposes OpenAI-compatible embeddings."""

    def __init__(self, api_key: str, model: str = "openai/text-embedding-3-small"):
        from openai import OpenAI

        self.client = OpenAI(
            api_key=api_key,
            base_url="https://openrouter.ai/api/v1",
        )
        self.model = model

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        resp = self.client.embeddings.create(model=self.model, input=texts)
        return [d.embedding for d in resp.data]


class OllamaEmbeddings(EmbeddingProvider):
    def __init__(self, host: Optional[str] = None, model: str = "nomic-embed-text"):
        import ollama

        self.client = ollama.Client(host=host or get_settings().ollama_host)
        self.model = model

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for t in texts:
            r = self.client.embeddings(model=self.model, prompt=t)
            out.append(r["embedding"])
        return out


def get_embedding_provider(
    provider: str,
    model: str,
    db: Session,
    user_id: int,
) -> EmbeddingProvider:
    provider = provider.lower()
    if provider == "openai":
        key = get_user_api_key(db, user_id, "openai")
        if not key:
            raise RuntimeError("OpenAI API key not configured. Add it in Settings.")
        return OpenAIEmbeddings(api_key=key, model=model)
    if provider in {"gemini", "google"}:
        key = get_user_api_key(db, user_id, "gemini")
        if not key:
            raise RuntimeError("Gemini API key not configured. Add it in Settings.")
        return GeminiEmbeddings(api_key=key, model=model)
    if provider == "openrouter":
        key = get_user_api_key(db, user_id, "openrouter")
        if not key:
            raise RuntimeError("OpenRouter API key not configured. Add it in Settings.")
        return OpenRouterEmbeddings(api_key=key, model=model)
    if provider == "ollama":
        return OllamaEmbeddings(model=model)
    raise ValueError(f"Unsupported embedding provider: {provider}")


# ---------------- LLMs ----------------

class LLMProvider:
    def complete(self, system: str, user: str, *, temperature: float = 0.2, max_tokens: int = 1024) -> str:
        raise NotImplementedError


class OpenAILLM(LLMProvider):
    def __init__(self, api_key: str, model: str = "gpt-4o-mini"):
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key)
        self.model = model

    def complete(self, system: str, user: str, *, temperature: float = 0.2, max_tokens: int = 1024) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return resp.choices[0].message.content or ""


class AnthropicLLM(LLMProvider):
    def __init__(self, api_key: str, model: str = "claude-3-5-haiku-latest"):
        import anthropic

        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model

    def complete(self, system: str, user: str, *, temperature: float = 0.2, max_tokens: int = 1024) -> str:
        resp = self.client.messages.create(
            model=self.model,
            system=system,
            max_tokens=max_tokens,
            temperature=temperature,
            messages=[{"role": "user", "content": user}],
        )
        parts = []
        for block in resp.content:
            if getattr(block, "type", None) == "text":
                parts.append(block.text)
        return "".join(parts)


class GeminiLLM(LLMProvider):
    def __init__(self, api_key: str, model: str = "gemini-1.5-flash"):
        import google.generativeai as genai

        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(model)

    def complete(self, system: str, user: str, *, temperature: float = 0.2, max_tokens: int = 1024) -> str:
        resp = self.model.generate_content(
            f"{system}\n\n{user}",
            generation_config={"temperature": temperature, "max_output_tokens": max_tokens},
        )
        return resp.text or ""


class OpenRouterLLM(LLMProvider):
    """OpenRouter exposes an OpenAI-compatible chat API."""

    def __init__(self, api_key: str, model: str = "openai/gpt-4o-mini"):
        from openai import OpenAI

        self.client = OpenAI(
            api_key=api_key,
            base_url="https://openrouter.ai/api/v1",
        )
        self.model = model

    def complete(self, system: str, user: str, *, temperature: float = 0.2, max_tokens: int = 1024) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return resp.choices[0].message.content or ""


class OllamaLLM(LLMProvider):
    def __init__(self, host: Optional[str] = None, model: str = "llama3.1"):
        import ollama

        self.client = ollama.Client(host=host or get_settings().ollama_host)
        self.model = model

    def complete(self, system: str, user: str, *, temperature: float = 0.2, max_tokens: int = 1024) -> str:
        resp = self.client.chat(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            options={"temperature": temperature, "num_predict": max_tokens},
        )
        return resp["message"]["content"]


def get_llm_provider(
    provider: str,
    model: str,
    db: Session,
    user_id: int,
) -> LLMProvider:
    provider = provider.lower()
    if provider == "openai":
        key = get_user_api_key(db, user_id, "openai")
        if not key:
            raise RuntimeError("OpenAI API key not configured. Add it in Settings.")
        return OpenAILLM(api_key=key, model=model)
    if provider == "anthropic":
        key = get_user_api_key(db, user_id, "anthropic")
        if not key:
            raise RuntimeError("Anthropic API key not configured. Add it in Settings.")
        return AnthropicLLM(api_key=key, model=model)
    if provider in {"gemini", "google"}:
        key = get_user_api_key(db, user_id, "gemini")
        if not key:
            raise RuntimeError("Gemini API key not configured. Add it in Settings.")
        return GeminiLLM(api_key=key, model=model)
    if provider == "openrouter":
        key = get_user_api_key(db, user_id, "openrouter")
        if not key:
            raise RuntimeError("OpenRouter API key not configured. Add it in Settings.")
        return OpenRouterLLM(api_key=key, model=model)
    if provider == "ollama":
        return OllamaLLM(model=model)
    raise ValueError(f"Unsupported LLM provider: {provider}")


SUPPORTED_LLM_PROVIDERS = {
    "openai": ["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini", "gpt-3.5-turbo"],
    "anthropic": ["claude-3-5-haiku-latest", "claude-3-5-sonnet-latest", "claude-3-opus-latest"],
    "gemini": ["gemini-1.5-flash", "gemini-1.5-pro", "gemini-2.0-flash-exp"],
    "openrouter": [
        "openai/gpt-4o-mini",
        "openai/gpt-4o",
        "anthropic/claude-3.5-haiku",
        "google/gemini-flash-1.5",
        "meta-llama/llama-3.1-70b-instruct",
    ],
    "ollama": ["llama3.1", "llama3.2", "mistral", "qwen2.5"],
}

SUPPORTED_EMBEDDING_PROVIDERS = {
    "openai": ["text-embedding-3-small", "text-embedding-3-large"],
    "gemini": ["text-embedding-004"],
    "openrouter": [
        "openai/text-embedding-3-small",
        "openai/text-embedding-3-large",
    ],
    "ollama": ["nomic-embed-text", "mxbai-embed-large"],
}
