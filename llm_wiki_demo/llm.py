from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from collections.abc import Iterable
from typing import Any

from .errors import LLMError


_ENV_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def read_dotenv(path: str | Path) -> dict[str, str]:
    """Read a small, deterministic dotenv subset without mutating os.environ."""
    env_path = Path(path)
    if not env_path.is_file():
        return {}
    try:
        lines = env_path.read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeError) as exc:
        raise LLMError(f"cannot read .env file {env_path}: {exc}") from exc
    values: dict[str, str] = {}
    for line_number, raw_line in enumerate(lines, 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        if "=" not in line:
            raise LLMError(f"invalid .env line {line_number} in {env_path}: expected KEY=VALUE")
        key, raw_value = line.split("=", 1)
        key = key.strip()
        if not _ENV_KEY.fullmatch(key):
            raise LLMError(f"invalid .env key at line {line_number} in {env_path}: {key!r}")
        raw_value = raw_value.strip()
        if raw_value.startswith("'"):
            match = re.fullmatch(r"'([^']*)'(?:\s+#.*)?", raw_value)
            if match is None:
                raise LLMError(f"unclosed quoted value at .env line {line_number} in {env_path}")
            value = match.group(1)
        elif raw_value.startswith('"'):
            match = re.fullmatch(r'"((?:\\.|[^"\\])*)"(?:\s+#.*)?', raw_value)
            if match is None:
                raise LLMError(f"unclosed quoted value at .env line {line_number} in {env_path}")
            value = (
                match.group(1)
                .replace(r"\n", "\n")
                .replace(r"\r", "\r")
                .replace(r"\t", "\t")
                .replace(r'\"', '"')
                .replace(r"\\", "\\")
            )
        else:
            value = re.split(r"\s+#", raw_value, maxsplit=1)[0].rstrip()
        values[key] = value
    return values


def dotenv_values(paths: Iterable[str | Path]) -> dict[str, str]:
    """Merge dotenv files in order; the first definition wins."""
    merged: dict[str, str] = {}
    seen_paths: set[Path] = set()
    for path in paths:
        candidate = Path(path).expanduser().resolve()
        if candidate in seen_paths:
            continue
        seen_paths.add(candidate)
        for key, value in read_dotenv(candidate).items():
            merged.setdefault(key, value)
    return merged


def default_dotenv_paths(workspace: str | Path | None = None) -> tuple[Path, ...]:
    project_root = Path(__file__).resolve().parent.parent
    paths = [Path.cwd() / ".env"]
    if workspace is not None:
        paths.append(Path(workspace).expanduser().resolve() / ".env")
    paths.append(project_root / ".env")
    return tuple(paths)


class OpenAICompatibleLLM:
    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout: float = 120.0,
        env_files: Iterable[str | Path] | None = None,
    ):
        file_values = dotenv_values(env_files or default_dotenv_paths())
        self.base_url = (
            base_url
            or os.getenv("OPENAI_BASE_URL")
            or file_values.get("OPENAI_BASE_URL")
            or "https://api.openai.com/v1"
        ).rstrip("/")
        self.api_key = api_key or os.getenv("OPENAI_API_KEY") or file_values.get("OPENAI_API_KEY")
        self.model = model or os.getenv("OPENAI_MODEL") or file_values.get("OPENAI_MODEL")
        self.timeout = timeout

    def complete_json(self, system: str, user: str) -> dict[str, Any]:
        if not self.api_key:
            raise LLMError("OPENAI_API_KEY is not set")
        if not self.model:
            raise LLMError("OPENAI_MODEL is not set")
        request_body = {
            "model": self.model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        request = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=json.dumps(request_body, ensure_ascii=False).encode("utf-8"),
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
            raise LLMError(f"LLM HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise LLMError(f"LLM request failed: {exc}") from exc
        try:
            content = payload["choices"][0]["message"]["content"]
            value = json.loads(content)
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
            raise LLMError("LLM response did not contain a JSON object") from exc
        if not isinstance(value, dict):
            raise LLMError("LLM response must be a JSON object")
        return value

