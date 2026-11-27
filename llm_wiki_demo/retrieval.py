from __future__ import annotations

from pathlib import PurePosixPath

from .embedding import Embedder
from .errors import EmbeddingError, ValidationError
from .semantic import directory_uri
from .vector_index import INDEX_FILENAME, index_metadata, search_index
from .workspace import Workspace


def _scope_uri(value: str) -> str:
    normalized = value.strip().replace("\\", "/")
    if normalized.startswith("wiki:///"):
        normalized = normalized[len("wiki:///") :]
    normalized = normalized.strip("/")
    if not normalized:
        return directory_uri("")
    path = PurePosixPath(normalized)
    if path.is_absolute() or any(part in {"", ".", ".."} or part.startswith(".") for part in path.parts):
        raise ValidationError(f"unsafe retrieval directory: {value}")
    return directory_uri(path.as_posix())


def find(
    workspace: Workspace,
    embedder: Embedder,
    query: str,
    *,
    under: str = "",
    levels: set[int] | None = None,
    limit: int = 10,
) -> list[dict]:
    query = query.strip()
    if not query:
        raise ValidationError("search query must not be empty")
    levels = levels or {0, 1, 2}
    if not levels or not levels <= {0, 1, 2}:
        raise ValidationError("search levels must be selected from 0, 1 and 2")
    if limit < 1 or limit > 100:
        raise ValidationError("search limit must be between 1 and 100")
    manifest = workspace.load_manifest()
    state = manifest.get("vector_index", {})
    if not isinstance(state, dict) or not state or state.get("stale", True):
        raise EmbeddingError("vector index is missing or stale; run reindex with embedding configured")
    index_path = workspace.meta_dir / INDEX_FILENAME
    metadata = index_metadata(index_path)
    if metadata["model"] != embedder.model or state.get("model") != embedder.model:
        raise EmbeddingError(
            f"vector index uses model {metadata['model']!r}; configure it or run reindex"
        )
    if state.get("content_hash") != metadata["content_hash"]:
        raise EmbeddingError("vector index metadata is inconsistent; run reindex")
    vectors = embedder.embed([query])
    if len(vectors) != 1:
        raise EmbeddingError("embedding service did not return one query vector")
    if len(vectors[0]) != metadata["dimension"]:
        raise EmbeddingError("query embedding dimension differs from the stored index")
    return search_index(
        index_path,
        vectors[0],
        uri_prefix=_scope_uri(under),
        levels=levels,
        limit=limit,
    )
