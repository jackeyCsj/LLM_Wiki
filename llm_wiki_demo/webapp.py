from __future__ import annotations

import json
import mimetypes
import os
import re
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path, PurePosixPath
from typing import Any, Callable
from urllib.parse import parse_qs, urlsplit

from .compiler import Compiler
from .embedding import Embedder, embedding_from_env
from .errors import DemoError, ValidationError
from .llm import OpenAICompatibleLLM, default_dotenv_paths
from .retrieval import find as find_wiki
from .vector_index import INDEX_FILENAME
from .workspace import (
    DEFAULT_MAX_SOURCE_CHARS,
    INTERNAL_SIDECARS,
    SUPPORTED_EXTENSIONS,
    Workspace,
)

MAX_REQUEST_BYTES = 1_000_000
MAX_PREVIEW_CHARS = 500_000
ASSET_NAMES = frozenset({"index.html", "app.js", "app.css"})


def default_workspace_root() -> Path:
    """Return the project-owned directory exposed by the web console."""

    return Path(__file__).resolve().parent.parent / "workspace"


def _workspace_name(value: Any) -> str:
    if not isinstance(value, str):
        raise ValidationError("工作区名称不能为空")
    name = value.strip()
    if not name or len(name) > 80:
        raise ValidationError("工作区名称长度必须为 1–80 个字符")
    if name in {".", ".."} or name.startswith("."):
        raise ValidationError("工作区名称不能是隐藏目录或相对路径")
    if any(ord(char) < 32 or char in '<>:"/\\|?*' for char in name):
        raise ValidationError("工作区名称包含 Windows 不允许的字符")
    if name[-1] in {" ", "."}:
        raise ValidationError("工作区名称不能以空格或点结尾")
    return name


def _integer(value: Any, field: str, *, minimum: int, maximum: int) -> int:
    if isinstance(value, bool):
        raise ValidationError(f"{field} 必须是整数")
    try:
        result = int(value)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{field} 必须是整数") from exc
    if result < minimum or result > maximum:
        raise ValidationError(f"{field} 必须在 {minimum}–{maximum} 之间")
    return result


def _file_level(relative: str) -> str:
    path = PurePosixPath(relative)
    if path.name == ".abstract.md":
        return "L0"
    if path.name == ".overview.md":
        return "L1"
    if path.parts and path.parts[0] == "sources":
        return "SOURCE"
    if relative == "index.md":
        return "INDEX"
    return "L2"


def _tree(files: list[str]) -> list[dict[str, Any]]:
    root: dict[str, Any] = {"children": {}}
    for relative in sorted(set(files)):
        current = root
        parts = PurePosixPath(relative).parts
        for index, part in enumerate(parts):
            is_file = index == len(parts) - 1
            children = current.setdefault("children", {})
            node = children.setdefault(
                part,
                {
                    "name": part,
                    "path": PurePosixPath(*parts[: index + 1]).as_posix(),
                    "kind": "file" if is_file else "directory",
                    "children": {},
                },
            )
            if is_file:
                node["level"] = _file_level(relative)
            current = node

    level_order = {"L0": 0, "L1": 1, "INDEX": 2, "L2": 3, "SOURCE": 4}

    def materialize(node: dict[str, Any]) -> dict[str, Any]:
        children = [materialize(child) for child in node.pop("children", {}).values()]
        children.sort(
            key=lambda child: (
                0 if child["kind"] == "directory" else 1,
                level_order.get(child.get("level", ""), 9),
                child["name"].casefold(),
            )
        )
        if children:
            node["children"] = children
        return node

    values = [materialize(item) for item in root["children"].values()]
    values.sort(key=lambda item: (0 if item["kind"] == "directory" else 1, item["name"].casefold()))
    return values


class WorkspaceWebService:
    """Application service used by both the HTTP handler and unit tests."""

    def __init__(
        self,
        workspace_root: str | Path | None = None,
        *,
        compiler_factory: Callable[[Workspace, int], Compiler] | None = None,
        embedder_factory: Callable[[Path], Embedder | None] | None = None,
    ):
        self.workspace_root = Path(workspace_root or default_workspace_root()).expanduser().resolve()
        self.workspace_root.mkdir(parents=True, exist_ok=True)
        self.project_root = self.workspace_root.parent
        self._compiler_factory = compiler_factory
        self._embedder_factory = embedder_factory or embedding_from_env

    def _workspace(self, workspace_id: Any) -> Workspace:
        if not isinstance(workspace_id, str):
            raise ValidationError("请选择工作区")
        name = _workspace_name(workspace_id)
        target = (self.workspace_root / name).resolve()
        if target.parent != self.workspace_root:
            raise ValidationError("工作区路径超出受控目录")
        workspace = Workspace(target)
        workspace.require_initialized()
        return workspace

    def _compiler(self, workspace: Workspace, max_source_chars: int) -> Compiler:
        if self._compiler_factory is not None:
            return self._compiler_factory(workspace, max_source_chars)
        return Compiler(
            workspace,
            OpenAICompatibleLLM(env_files=default_dotenv_paths(workspace.root)),
            embedder=self._embedder_factory(workspace.root),
            max_source_chars=max_source_chars,
        )

    def _status(self, workspace: Workspace) -> dict[str, Any]:
        manifest = workspace.load_manifest()
        sources = workspace.load_sources()
        hashes = {source.source_id: source.sha256 for source in sources}
        baseline = manifest.get("compiled_source_hashes", {})
        pending = sorted(
            set(hashes) - set(baseline)
            | {source_id for source_id, digest in hashes.items() if baseline.get(source_id) != digest}
            | (set(baseline) - set(hashes))
        )
        vector = manifest.get("vector_index", {})
        vector = dict(vector) if isinstance(vector, dict) else {}
        vector["stale"] = vector.get("stale", True) or not (
            workspace.meta_dir / INDEX_FILENAME
        ).is_file()
        return {
            "source_files": len(sources),
            "source_chars": sum(len(source.content) for source in sources),
            "pending_source_changes": pending,
            "wiki_pages": len([path for path in workspace.page_paths() if path != "index.md"]),
            "semantic_directories": len(manifest.get("directories", {})),
            "unfixed_conflicts": sum(
                item.get("record", {}).get("state") == "unfixed"
                for item in manifest.get("conflicts", {}).values()
            ),
            "vector_index": vector,
            "last_run": manifest.get("last_run"),
        }

    def _files(self, workspace: Workspace) -> list[str]:
        output: list[str] = []
        for path in workspace.root.rglob("*"):
            if not path.is_file():
                continue
            relative = path.relative_to(workspace.root).as_posix()
            parts = PurePosixPath(relative).parts
            if not parts or parts[0] == ".llm-wiki":
                continue
            if any(part.startswith(".") for part in parts[:-1]):
                continue
            if path.name.startswith(".") and path.name not in INTERNAL_SIDECARS:
                continue
            if path.suffix.lower() not in SUPPORTED_EXTENSIONS and path.name not in INTERNAL_SIDECARS:
                continue
            output.append(relative)
        return sorted(output)

    def list_workspaces(self) -> dict[str, Any]:
        workspaces = []
        for candidate in sorted(self.workspace_root.iterdir(), key=lambda path: path.name.casefold()):
            if not candidate.is_dir() or candidate.name.startswith("."):
                continue
            try:
                if candidate.resolve().parent != self.workspace_root:
                    continue
            except OSError:
                continue
            workspace = Workspace(candidate)
            try:
                workspace.require_initialized()
                status = self._status(workspace)
            except DemoError:
                continue
            workspaces.append(
                {
                    "id": candidate.name,
                    "name": candidate.name,
                    "status": status,
                    "tree": _tree(self._files(workspace)),
                }
            )
        return {"workspace_root": str(self.workspace_root), "workspaces": workspaces}

    def initialize(self, payload: dict[str, Any]) -> dict[str, Any]:
        name = _workspace_name(payload.get("name"))
        target = (self.workspace_root / name).resolve()
        if target.parent != self.workspace_root:
            raise ValidationError("工作区路径超出受控目录")
        if target.exists() and not target.is_dir():
            raise ValidationError("同名路径已存在且不是目录")
        if target.exists() and any(target.iterdir()) and not (target / ".llm-wiki" / "manifest.json").is_file():
            raise ValidationError("同名目录已存在且不是 LLM Wiki 工作区")
        workspace = Workspace(target)
        workspace.initialize()
        return {"workspace": name, "path": str(target), "status": "initialized"}

    def ingest(self, payload: dict[str, Any]) -> dict[str, Any]:
        workspace = self._workspace(payload.get("workspace"))
        raw_path = payload.get("path")
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise ValidationError("请输入待导入文件或目录路径")
        source_path = Path(raw_path.strip()).expanduser()
        if not source_path.is_absolute():
            source_path = self.project_root / source_path
        mode = payload.get("mode", "add")
        if mode not in {"add", "overwrite", "sync"}:
            raise ValidationError("导入模式必须是 add、overwrite 或 sync")
        with workspace.lock():
            report = workspace.ingest(
                source_path,
                str(payload.get("name", "")),
                overwrite=mode == "overwrite",
                sync=mode == "sync",
            )
        return {"workspace": workspace.root.name, "report": report}

    def compile(self, payload: dict[str, Any]) -> dict[str, Any]:
        workspace = self._workspace(payload.get("workspace"))
        maximum = _integer(
            payload.get("max_source_chars", DEFAULT_MAX_SOURCE_CHARS),
            "最大来源字符数",
            minimum=1,
            maximum=10_000_000,
        )
        instruction = payload.get("instruction", "")
        if not isinstance(instruction, str):
            raise ValidationError("补充要求必须是文本")
        result = self._compiler(workspace, maximum).compile(
            instruction,
            force_full=bool(payload.get("force_full", False)),
        )
        return result.to_dict()

    def reindex(self, payload: dict[str, Any]) -> dict[str, Any]:
        workspace = self._workspace(payload.get("workspace"))
        return self._compiler(workspace, DEFAULT_MAX_SOURCE_CHARS).reindex()

    def find(self, payload: dict[str, Any]) -> dict[str, Any]:
        workspace = self._workspace(payload.get("workspace"))
        raw_levels = payload.get("levels", [0, 1, 2])
        if not isinstance(raw_levels, list):
            raise ValidationError("检索层级必须是数组")
        try:
            levels = {int(item) for item in raw_levels}
        except (TypeError, ValueError) as exc:
            raise ValidationError("检索层级只能选择 L0、L1、L2") from exc
        limit = _integer(payload.get("limit", 10), "结果数量", minimum=1, maximum=100)
        query = payload.get("query", "")
        under = payload.get("under", "")
        if not isinstance(query, str) or not isinstance(under, str):
            raise ValidationError("查询和目录范围必须是文本")
        embedder = self._embedder_factory(workspace.root)
        if embedder is None:
            raise ValidationError("embedding 未配置，请先设置 LLM_WIKI_EMBEDDING_MODEL")
        results = find_wiki(
            workspace,
            embedder,
            query,
            under=under,
            levels=levels,
            limit=limit,
        )
        return {"query": query.strip(), "count": len(results), "results": results}

    def read_file(self, workspace_id: Any, relative: Any) -> dict[str, Any]:
        workspace = self._workspace(workspace_id)
        if not isinstance(relative, str) or not relative:
            raise ValidationError("文件路径不能为空")
        normalized = relative.replace("\\", "/")
        path = PurePosixPath(normalized)
        if path.is_absolute() or not path.parts or path.parts[0] == ".llm-wiki":
            raise ValidationError("不能读取内部元数据文件")
        target = workspace.path(normalized)
        if not target.is_file():
            raise ValidationError(f"文件不存在：{normalized}")
        if target.suffix.lower() not in SUPPORTED_EXTENSIONS and target.name not in INTERNAL_SIDECARS:
            raise ValidationError("前端只预览受支持的文本文件")
        content = target.read_text(encoding="utf-8")
        if len(content) > MAX_PREVIEW_CHARS:
            content = content[:MAX_PREVIEW_CHARS] + "\n\n[预览已截断]"
        return {"workspace": workspace.root.name, "path": normalized, "level": _file_level(normalized), "content": content}


def _handler(service: WorkspaceWebService) -> type[BaseHTTPRequestHandler]:
    web_root = Path(__file__).resolve().parent / "web"

    class Handler(BaseHTTPRequestHandler):
        server_version = "LLMWikiDemo/0.3"

        def log_message(self, format: str, *args: Any) -> None:
            print(f"[web] {self.address_string()} - {format % args}")

        def _headers(self, status: int, content_type: str, length: int) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(length))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self'; connect-src 'self'; img-src 'self' data:",
            )
            self.end_headers()

        def _bytes(self, content: bytes, content_type: str, status: int = 200) -> None:
            self._headers(status, content_type, len(content))
            self.wfile.write(content)

        def _json(self, value: Any, status: int = 200) -> None:
            content = json.dumps(value, ensure_ascii=False, indent=2).encode("utf-8")
            self._bytes(content, "application/json; charset=utf-8", status)

        def _error(self, exc: Exception) -> None:
            status = HTTPStatus.BAD_REQUEST if isinstance(exc, (DemoError, ValueError, json.JSONDecodeError)) else HTTPStatus.INTERNAL_SERVER_ERROR
            self._json({"ok": False, "error": str(exc) or type(exc).__name__}, int(status))

        def _payload(self) -> dict[str, Any]:
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError as exc:
                raise ValidationError("无效的请求长度") from exc
            if length < 1 or length > MAX_REQUEST_BYTES:
                raise ValidationError("请求体为空或过大")
            value = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(value, dict):
                raise ValidationError("请求体必须是 JSON 对象")
            return value

        def do_GET(self) -> None:
            try:
                parsed = urlsplit(self.path)
                if parsed.path == "/api/workspaces":
                    self._json({"ok": True, "data": service.list_workspaces()})
                    return
                if parsed.path == "/api/file":
                    query = parse_qs(parsed.query)
                    value = service.read_file(
                        query.get("workspace", [""])[0],
                        query.get("path", [""])[0],
                    )
                    self._json({"ok": True, "data": value})
                    return
                asset = "index.html" if parsed.path in {"", "/"} else parsed.path.lstrip("/")
                if asset not in ASSET_NAMES and not asset.startswith("assets/"):
                    self._json({"ok": False, "error": "not found"}, 404)
                    return
                target = (web_root / asset).resolve()
                try:
                    target.relative_to(web_root.resolve())
                except ValueError as exc:
                    raise ValidationError("非法静态资源路径") from exc
                if not target.is_file():
                    self._json({"ok": False, "error": "前端尚未构建，请运行 npm run build"}, 404)
                    return
                content_type = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
                if content_type.startswith("text/") or target.suffix in {".js", ".css"}:
                    content_type += "; charset=utf-8"
                self._bytes(target.read_bytes(), content_type)
            except Exception as exc:
                self._error(exc)

        def do_POST(self) -> None:
            try:
                path = urlsplit(self.path).path
                routes: dict[str, Callable[[dict[str, Any]], Any]] = {
                    "/api/init": service.initialize,
                    "/api/ingest": service.ingest,
                    "/api/compile": service.compile,
                    "/api/reindex": service.reindex,
                    "/api/find": service.find,
                }
                operation = routes.get(path)
                if operation is None:
                    self._json({"ok": False, "error": "not found"}, 404)
                    return
                result = operation(self._payload())
                self._json({"ok": True, "data": result})
            except Exception as exc:
                self._error(exc)

    return Handler


def create_server(
    workspace_root: str | Path | None = None,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    service: WorkspaceWebService | None = None,
) -> ThreadingHTTPServer:
    application = service or WorkspaceWebService(workspace_root)
    server = ThreadingHTTPServer((host, port), _handler(application))
    server.daemon_threads = True
    return server


def run_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
) -> None:
    if not (0 <= port <= 65535):
        raise ValidationError("端口必须在 0–65535 之间")
    server = create_server(default_workspace_root(), host=host, port=port)
    actual_port = server.server_address[1]
    url = f"http://{host}:{actual_port}/"
    print(f"LLM Wiki Web Console: {url}")
    print(f"Workspace root: {default_workspace_root()}")
    print("Press Ctrl+C to stop.")
    if open_browser:
        threading.Timer(0.35, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
