from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time
import uuid
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from typing import Any, Iterator

from .errors import DemoError, ValidationError
from .models import Source

SUPPORTED_EXTENSIONS = {".md", ".markdown", ".txt", ".json", ".yaml", ".yml"}
MANIFEST_VERSION = 1
DEFAULT_MAX_SOURCE_CHARS = 120_000
INTERNAL_SIDECARS = frozenset({".abstract.md", ".overview.md"})


def sha256_text(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def safe_relative_path(value: str, *, allow_sidecars: bool = False) -> str:
    path = PurePosixPath(value.replace("\\", "/"))
    if path.is_absolute() or not path.parts or any(part in {"", ".", ".."} for part in path.parts):
        raise ValidationError(f"unsafe relative path: {value}")
    hidden = [part for part in path.parts if part.startswith(".")]
    if hidden and not (
        allow_sidecars
        and len(hidden) == 1
        and path.parts[-1] in INTERNAL_SIDECARS
        and hidden[0] == path.parts[-1]
    ):
        raise ValidationError(f"hidden path segments are not allowed: {value}")
    return path.as_posix()


def validate_set_name(name: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", name):
        raise ValidationError("source set name must use 1-64 letters, digits, dots, underscores or hyphens")
    return name


def empty_manifest() -> dict[str, Any]:
    return {
        "version": MANIFEST_VERSION,
        "source_sets": {},
        "compiled_source_hashes": {},
        "source_claims": {},
        "pages": {},
        "directories": {},
        "vector_index": {},
        "conflicts": {},
        "last_run": None,
    }


class Workspace:
    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser().resolve()
        self.sources_dir = self.root / "sources"
        self.meta_dir = self.root / ".llm-wiki"
        self.manifest_path = self.meta_dir / "manifest.json"
        self.transactions_dir = self.meta_dir / "transactions"
        self.lock_path = self.meta_dir / "workspace.lock"

    def initialize(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self.sources_dir.mkdir(exist_ok=True)
        self.meta_dir.mkdir(exist_ok=True)
        self.transactions_dir.mkdir(exist_ok=True)
        if not self.manifest_path.exists():
            self.save_manifest(empty_manifest())

    def require_initialized(self) -> None:
        if not self.manifest_path.is_file() or not self.sources_dir.is_dir():
            raise DemoError(f"not an initialized LLM Wiki workspace: {self.root}")

    @contextmanager
    def lock(self, timeout: float = 10.0) -> Iterator[None]:
        self.require_initialized()
        deadline = time.monotonic() + timeout
        descriptor = None
        while descriptor is None:
            try:
                descriptor = os.open(self.lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                os.write(descriptor, f"{os.getpid()}\n".encode())
            except FileExistsError:
                if time.monotonic() >= deadline:
                    raise DemoError("workspace is locked by another operation")
                try:
                    stale = time.time() - self.lock_path.stat().st_mtime > 300
                    if stale:
                        self.lock_path.unlink(missing_ok=True)
                        continue
                except FileNotFoundError:
                    continue
                time.sleep(0.05)
        try:
            yield
        finally:
            if descriptor is not None:
                os.close(descriptor)
            self.lock_path.unlink(missing_ok=True)

    def load_manifest(self) -> dict[str, Any]:
        self.require_initialized()
        try:
            value = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise DemoError(f"cannot read workspace manifest: {exc}") from exc
        if not isinstance(value, dict) or value.get("version") != MANIFEST_VERSION:
            raise DemoError("unsupported or invalid workspace manifest")
        for key, default in empty_manifest().items():
            value.setdefault(key, default)
        return value

    def save_manifest(self, value: dict[str, Any]) -> None:
        self.meta_dir.mkdir(parents=True, exist_ok=True)
        temporary = self.manifest_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, self.manifest_path)

    def path(self, relative: str) -> Path:
        normalized = safe_relative_path(relative, allow_sidecars=True)
        target = (self.root / Path(*PurePosixPath(normalized).parts)).resolve()
        try:
            target.relative_to(self.root)
        except ValueError as exc:
            raise ValidationError(f"path escapes workspace: {relative}") from exc
        return target

    def ingest(
        self,
        input_path: str | Path,
        name: str,
        *,
        sync: bool = False,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        self.initialize()
        validate_set_name(name)
        root = Path(input_path).expanduser().resolve(strict=True)
        if root.is_file():
            candidates = [(root, root.name)]
            selected_root = root.parent
        elif root.is_dir():
            selected_root = root
            candidates = []
            for current, dirs, files in os.walk(root, followlinks=False):
                current_path = Path(current)
                dirs[:] = sorted(d for d in dirs if not d.startswith("."))
                for file_name in sorted(files):
                    if file_name.startswith("."):
                        continue
                    source_path = current_path / file_name
                    candidates.append((source_path, source_path.relative_to(root).as_posix()))
        else:
            raise ValidationError(f"input is neither a file nor a directory: {root}")

        accepted: list[tuple[Path, str, str]] = []
        rejected: list[str] = []
        for source_path, relative in candidates:
            if source_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                rejected.append(f"unsupported: {relative}")
                continue
            resolved = source_path.resolve(strict=True)
            try:
                resolved.relative_to(selected_root)
            except ValueError:
                rejected.append(f"symlink escapes import root: {relative}")
                continue
            normalized = safe_relative_path(relative)
            try:
                content = resolved.read_text(encoding="utf-8-sig")
            except (OSError, UnicodeError) as exc:
                rejected.append(f"unreadable UTF-8: {relative} ({exc})")
                continue
            accepted.append((resolved, normalized, content))

        set_dir = self.sources_dir / name
        set_dir.mkdir(parents=True, exist_ok=True)
        manifest = self.load_manifest()
        previous = manifest["source_sets"].get(name, {}).get("files", {})
        if not accepted and not (sync and previous):
            raise ValidationError("no supported readable text files found\n" + "\n".join(rejected))
        next_files: dict[str, dict[str, Any]] = {} if sync else dict(previous)
        accepted_relatives: set[str] = set()
        report: dict[str, Any] = {"added": [], "changed": [], "unchanged": [], "removed": [], "rejected": rejected}
        staged: list[tuple[Path, Path]] = []
        for source_path, relative, content in accepted:
            destination_relative = safe_relative_path(f"sources/{name}/{relative}")
            destination = self.path(destination_relative)
            digest = sha256_text(content)
            existing = previous.get(relative)
            exists = destination.is_file()
            current_digest = sha256_text(destination.read_text(encoding="utf-8")) if exists else None
            if current_digest == digest:
                report["unchanged"].append(destination_relative)
            elif exists and not (sync or overwrite):
                raise ValidationError(
                    f"{destination_relative} already exists; pass --overwrite or --sync to replace it"
                )
            elif exists:
                report["changed"].append(destination_relative)
            else:
                report["added"].append(destination_relative)
            next_files[relative] = {"sha256": digest, "chars": len(content), "source_id": destination_relative}
            accepted_relatives.add(relative)
            if current_digest != digest:
                temporary = destination.with_name(destination.name + f".{uuid.uuid4().hex}.tmp")
                temporary.parent.mkdir(parents=True, exist_ok=True)
                temporary.write_text(content, encoding="utf-8", newline="")
                staged.append((temporary, destination))

        removed = set(previous) - accepted_relatives
        if sync:
            for relative in sorted(removed):
                report["removed"].append(f"sources/{name}/{relative}")

        try:
            for temporary, destination in staged:
                os.replace(temporary, destination)
            if sync:
                for relative in sorted(removed):
                    self.path(f"sources/{name}/{relative}").unlink(missing_ok=True)
            manifest["source_sets"][name] = {"files": next_files}
            self.save_manifest(manifest)
        except Exception:
            for temporary, _ in staged:
                temporary.unlink(missing_ok=True)
            raise
        finally:
            for temporary, _ in staged:
                temporary.unlink(missing_ok=True)
        return report

    def load_sources(self, max_chars: int = DEFAULT_MAX_SOURCE_CHARS) -> list[Source]:
        self.require_initialized()
        sources: list[Source] = []
        total = 0
        for path in sorted(self.sources_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            try:
                path.resolve().relative_to(self.root)
            except ValueError as exc:
                raise ValidationError(f"source symlink escapes workspace: {path}") from exc
            relative = path.relative_to(self.root).as_posix()
            try:
                content = path.read_text(encoding="utf-8")
            except (OSError, UnicodeError) as exc:
                raise ValidationError(f"source is not readable UTF-8: {relative}: {exc}") from exc
            total += len(content)
            sources.append(
                Source(
                    source_id=relative,
                    path=relative,
                    content=content,
                    sha256=sha256_text(content),
                    line_count=len(content.splitlines()),
                )
            )
        if total > max_chars:
            raise ValidationError(
                f"source corpus has {total} characters, exceeding limit {max_chars}; "
                "raise --max-source-chars or reduce the imported corpus"
            )
        return sources

    def page_paths(self) -> list[str]:
        paths = []
        for path in self.root.rglob("*.md"):
            relative = path.relative_to(self.root).as_posix()
            if relative.startswith(("sources/", ".llm-wiki/")):
                continue
            if path.name in INTERNAL_SIDECARS:
                continue
            if path.is_file():
                paths.append(relative)
        return sorted(paths)

