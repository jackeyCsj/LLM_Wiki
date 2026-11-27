from __future__ import annotations

import json
import math
import os
import urllib.error
import urllib.request
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Protocol

from .errors import EmbeddingError
from .llm import default_dotenv_paths, dotenv_values

DEFAULT_EMBEDDING_BATCH_SIZE = 20


class Embedder(Protocol):
    model: str

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class OpenAICompatibleEmbedding:
    """Small OpenAI-compatible embeddings client with deterministic validation."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float = 120.0,
        batch_size: int = DEFAULT_EMBEDDING_BATCH_SIZE,
    ):
        if not base_url.strip() or not api_key.strip() or not model.strip():
            raise EmbeddingError("embedding base URL, API key and model are required")
        if batch_size < 1:
            raise EmbeddingError("embedding batch size must be positive")
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.batch_size = batch_size

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        values: list[list[float]] = []
        dimension: int | None = None
        for offset in range(0, len(texts), self.batch_size):
            batch = list(texts[offset : offset + self.batch_size])
            if any(not isinstance(text, str) or not text.strip() for text in batch):
                raise EmbeddingError("embedding input must contain non-empty strings")
            request = urllib.request.Request(
                self.base_url + "/embeddings",
                data=json.dumps({"model": self.model, "input": batch}, ensure_ascii=False).encode("utf-8"),
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    payload = json.loads(response.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                detail = exc.read(1024).decode("utf-8", errors="replace")
                raise EmbeddingError(f"embedding HTTP {exc.code}: {detail}") from exc
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                raise EmbeddingError(f"embedding request failed: {exc}") from exc
            try:
                rows = sorted(payload["data"], key=lambda item: item["index"])
                vectors = [row["embedding"] for row in rows]
            except (KeyError, TypeError) as exc:
                raise EmbeddingError("embedding response did not contain indexed vectors") from exc
            if len(vectors) != len(batch):
                raise EmbeddingError("embedding response vector count does not match input count")
            for vector in vectors:
                if not isinstance(vector, list) or not vector:
                    raise EmbeddingError("embedding response contains an empty vector")
                try:
                    normalized = [float(item) for item in vector]
                except (TypeError, ValueError) as exc:
                    raise EmbeddingError("embedding vector contains a non-numeric value") from exc
                if any(not math.isfinite(item) for item in normalized):
                    raise EmbeddingError("embedding vector contains a non-finite value")
                if dimension is None:
                    dimension = len(normalized)
                elif len(normalized) != dimension:
                    raise EmbeddingError("embedding response contains inconsistent dimensions")
                values.append(normalized)
        return values


def embedding_from_env(
    workspace: str | Path | None = None,
    *,
    env_files: Iterable[str | Path] | None = None,
) -> OpenAICompatibleEmbedding | None:
    """Resolve an optional embedding service without treating the chat model as one."""

    values = dotenv_values(env_files or default_dotenv_paths(workspace))

    def setting(name: str, fallback: str | None = None) -> str:
        return os.getenv(name) or values.get(name, "") or (setting(fallback) if fallback else "")

    model = setting("LLM_WIKI_EMBEDDING_MODEL")
    if not model:
        return None
    base_url = setting("LLM_WIKI_EMBEDDING_BASE_URL", "OPENAI_BASE_URL") or "https://api.openai.com/v1"
    api_key = setting("LLM_WIKI_EMBEDDING_API_KEY", "OPENAI_API_KEY")
    if not api_key:
        raise EmbeddingError(
            "LLM_WIKI_EMBEDDING_MODEL is set but no embedding API key is available"
        )
    raw_batch_size = setting("LLM_WIKI_EMBEDDING_BATCH_SIZE") or str(
        DEFAULT_EMBEDDING_BATCH_SIZE
    )
    try:
        batch_size = int(raw_batch_size)
    except ValueError as exc:
        raise EmbeddingError(
            "LLM_WIKI_EMBEDDING_BATCH_SIZE must be a positive integer"
        ) from exc
    if batch_size < 1:
        raise EmbeddingError(
            "LLM_WIKI_EMBEDDING_BATCH_SIZE must be a positive integer"
        )
    return OpenAICompatibleEmbedding(
        base_url=base_url,
        api_key=api_key,
        model=model,
        batch_size=batch_size,
    )
