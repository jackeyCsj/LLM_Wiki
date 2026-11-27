from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
import tempfile
from array import array
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Sequence

from .embedding import Embedder
from .errors import EmbeddingError, ValidationError
from .semantic import DirectorySemantic, directory_uri
from .wiki_format import parse_page
from .workspace import Workspace, sha256_text

INDEX_FILENAME = "vector-index.sqlite"
INDEX_SCHEMA_VERSION = "1"
CHUNK_MAX_CHARS = 1_800


@dataclass(frozen=True)
class VectorRecord:
    record_id: str
    uri: str
    parent_uri: str
    level: int
    path: str
    title: str
    text: str
    content_sha256: str


def _parent_uri_for_path(path: str) -> str:
    parent = PurePosixPath(path).parent
    directory = "" if str(parent) == "." else parent.as_posix()
    return directory_uri(directory)


def _chunks(body: str, limit: int = CHUNK_MAX_CHARS) -> list[str]:
    sections = re_split_sections(body)
    chunks: list[str] = []
    current = ""
    for section in sections:
        section = section.strip()
        if not section:
            continue
        if len(section) > limit:
            if current:
                chunks.append(current)
                current = ""
            for offset in range(0, len(section), limit):
                chunks.append(section[offset : offset + limit].strip())
            continue
        candidate = section if not current else current + "\n\n" + section
        if len(candidate) > limit:
            chunks.append(current)
            current = section
        else:
            current = candidate
    if current:
        chunks.append(current)
    return chunks


def re_split_sections(body: str) -> list[str]:
    import re

    starts = [match.start() for match in re.finditer(r"(?m)^#{1,6}\s+", body)]
    if not starts:
        return [body]
    if starts[0] != 0:
        starts.insert(0, 0)
    starts.append(len(body))
    return [body[starts[index] : starts[index + 1]] for index in range(len(starts) - 1)]


def build_vector_records(
    workspace: Workspace,
    page_paths: list[str],
    overrides: dict[str, str],
    directories: list[DirectorySemantic],
) -> list[VectorRecord]:
    records: list[VectorRecord] = []
    for item in sorted(directories, key=lambda value: value.directory):
        parent = PurePosixPath(item.directory).parent if item.directory else None
        parent_directory = "" if parent is None or str(parent) == "." else parent.as_posix()
        parent_uri = directory_uri(parent_directory)
        for level, path, body in (
            (0, item.abstract_path, item.abstract_body),
            (1, item.overview_path, item.overview_body),
        ):
            text = f"directory: {item.uri}\nlevel: L{level}\n\n{body.strip()}"
            records.append(
                VectorRecord(
                    record_id=f"directory:{item.key}:L{level}",
                    uri=item.uri,
                    parent_uri=parent_uri,
                    level=level,
                    path=path,
                    title=PurePosixPath(item.directory).name or "Wiki",
                    text=text,
                    content_sha256=sha256_text(text),
                )
            )

    for path in sorted(set(page_paths)):
        content = overrides.get(path)
        if content is None:
            target = workspace.path(path)
            if not target.is_file():
                raise ValidationError(f"cannot index missing Wiki page: {path}")
            content = target.read_text(encoding="utf-8")
        metadata, body, _ = parse_page(content)
        title = str(metadata.get("title") or PurePosixPath(path).stem)
        description = str(metadata.get("description") or "")
        for index, chunk in enumerate(_chunks(body)):
            text = f"title: {title}\npath: {path}\ndescription: {description}\n\n{chunk}"
            records.append(
                VectorRecord(
                    record_id=f"page:{path}:chunk:{index:04d}",
                    uri="wiki:///" + path,
                    parent_uri=_parent_uri_for_path(path),
                    level=2,
                    path=path,
                    title=title,
                    text=text,
                    content_sha256=sha256_text(text),
                )
            )
    ids = [item.record_id for item in records]
    if len(ids) != len(set(ids)):
        raise ValidationError("vector record ids are not unique")
    return records


def record_digest(records: Sequence[VectorRecord]) -> str:
    payload = "\n".join(
        f"{item.record_id}\0{item.content_sha256}" for item in sorted(records, key=lambda value: value.record_id)
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _encode_vector(vector: Sequence[float]) -> bytes:
    return array("f", (float(item) for item in vector)).tobytes()


def _decode_vector(value: bytes) -> list[float]:
    output = array("f")
    output.frombytes(value)
    return list(output)


def _existing_vectors(path: Path, model: str) -> tuple[int | None, dict[str, tuple[str, list[float]]]]:
    if not path.is_file():
        return None, {}
    try:
        connection = sqlite3.connect(path)
        try:
            meta = dict(connection.execute("SELECT key, value FROM meta"))
            if meta.get("schema_version") != INDEX_SCHEMA_VERSION or meta.get("model") != model:
                return None, {}
            dimension = int(meta["dimension"])
            rows = connection.execute("SELECT id, content_sha256, vector FROM records").fetchall()
            return dimension, {
                record_id: (digest, _decode_vector(vector))
                for record_id, digest, vector in rows
            }
        finally:
            connection.close()
    except (OSError, sqlite3.Error, KeyError, TypeError, ValueError):
        return None, {}


def build_index_snapshot(
    records: Sequence[VectorRecord],
    embedder: Embedder,
    existing_path: Path,
) -> tuple[bytes, dict[str, Any]]:
    ordered = sorted(records, key=lambda item: item.record_id)
    old_dimension, old = _existing_vectors(existing_path, embedder.model)
    vectors: dict[str, list[float]] = {}
    changed: list[VectorRecord] = []
    for item in ordered:
        prior = old.get(item.record_id)
        if prior and prior[0] == item.content_sha256:
            vectors[item.record_id] = prior[1]
        else:
            changed.append(item)
    if changed:
        embedded = embedder.embed([item.text for item in changed])
        if len(embedded) != len(changed):
            raise EmbeddingError("embedding result count does not match changed vector records")
        for item, vector in zip(changed, embedded):
            vectors[item.record_id] = vector
    dimensions = {len(vector) for vector in vectors.values()}
    if not dimensions:
        raise EmbeddingError("cannot build an empty vector index")
    if len(dimensions) != 1 or 0 in dimensions:
        raise EmbeddingError("vector index contains inconsistent dimensions")
    dimension = next(iter(dimensions))
    if old_dimension is not None and not changed and old_dimension != dimension:
        raise EmbeddingError("existing vector index dimension is inconsistent")

    descriptor, temporary_name = tempfile.mkstemp(prefix="llm-wiki-index-", suffix=".sqlite")
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        connection = sqlite3.connect(temporary)
        try:
            connection.executescript(
                """
                PRAGMA journal_mode=DELETE;
                PRAGMA synchronous=FULL;
                CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE records (
                    id TEXT PRIMARY KEY,
                    uri TEXT NOT NULL,
                    parent_uri TEXT NOT NULL,
                    level INTEGER NOT NULL,
                    path TEXT NOT NULL,
                    title TEXT NOT NULL,
                    text TEXT NOT NULL,
                    content_sha256 TEXT NOT NULL,
                    vector BLOB NOT NULL
                );
                CREATE INDEX records_scope ON records(parent_uri, level);
                """
            )
            digest = record_digest(ordered)
            meta = {
                "schema_version": INDEX_SCHEMA_VERSION,
                "model": embedder.model,
                "dimension": str(dimension),
                "record_count": str(len(ordered)),
                "content_hash": digest,
            }
            connection.executemany("INSERT INTO meta(key, value) VALUES (?, ?)", meta.items())
            connection.executemany(
                """
                INSERT INTO records(id, uri, parent_uri, level, path, title, text, content_sha256, vector)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        item.record_id,
                        item.uri,
                        item.parent_uri,
                        item.level,
                        item.path,
                        item.title,
                        item.text,
                        item.content_sha256,
                        _encode_vector(vectors[item.record_id]),
                    )
                    for item in ordered
                ],
            )
            connection.commit()
        finally:
            connection.close()
        payload = temporary.read_bytes()
    except (OSError, sqlite3.Error) as exc:
        raise EmbeddingError(f"cannot build local vector index: {exc}") from exc
    finally:
        temporary.unlink(missing_ok=True)
    return payload, {
        "model": embedder.model,
        "dimension": dimension,
        "record_count": len(ordered),
        "content_hash": record_digest(ordered),
        "stale": False,
    }


def index_metadata(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise EmbeddingError("vector index does not exist; run compile or reindex with embedding configured")
    try:
        connection = sqlite3.connect(path)
        try:
            values = dict(connection.execute("SELECT key, value FROM meta"))
        finally:
            connection.close()
        return {
            "schema_version": values["schema_version"],
            "model": values["model"],
            "dimension": int(values["dimension"]),
            "record_count": int(values["record_count"]),
            "content_hash": values["content_hash"],
        }
    except (OSError, sqlite3.Error, KeyError, TypeError, ValueError) as exc:
        raise EmbeddingError(f"cannot read vector index metadata: {exc}") from exc


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise EmbeddingError("query embedding dimension does not match the vector index")
    numerator = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(item * item for item in left))
    right_norm = math.sqrt(sum(item * item for item in right))
    if not left_norm or not right_norm:
        return 0.0
    return numerator / (left_norm * right_norm)


def search_index(
    path: Path,
    query_vector: Sequence[float],
    *,
    uri_prefix: str,
    levels: set[int],
    limit: int,
) -> list[dict[str, Any]]:
    try:
        connection = sqlite3.connect(path)
        try:
            rows = connection.execute(
                "SELECT uri, level, path, title, text, vector FROM records"
            ).fetchall()
        finally:
            connection.close()
    except (OSError, sqlite3.Error) as exc:
        raise EmbeddingError(f"cannot search local vector index: {exc}") from exc
    scored = []
    for uri, level, record_path, title, text, raw_vector in rows:
        if level not in levels or not uri.startswith(uri_prefix):
            continue
        score = _cosine(query_vector, _decode_vector(raw_vector))
        scored.append(
            {
                "uri": uri,
                "level": level,
                "path": record_path,
                "title": title,
                "score": round(score, 6),
                "preview": text[:500],
            }
        )
    return sorted(scored, key=lambda item: (-item["score"], item["uri"], item["path"]))[:limit]
