from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .compiler import Compiler
from .embedding import embedding_from_env
from .errors import DemoError
from .llm import OpenAICompatibleLLM, default_dotenv_paths, dotenv_values
from .retrieval import find as find_wiki
from .vector_index import INDEX_FILENAME
from .workspace import DEFAULT_MAX_SOURCE_CHARS, Workspace


def _emit(value: Any, *, as_json: bool) -> None:
    if as_json:
        print(json.dumps(value, ensure_ascii=False, indent=2))
        return
    if isinstance(value, dict):
        for key, item in value.items():
            print(f"{key}: {item}")
    elif isinstance(value, list):
        if not value:
            print("(none)")
        for item in value:
            print(item if isinstance(item, str) else json.dumps(item, ensure_ascii=False))
    else:
        print(value)


def _compiler(
    workspace: Workspace,
    max_source_chars: int = DEFAULT_MAX_SOURCE_CHARS,
    *,
    with_embedding: bool = True,
) -> Compiler:
    return Compiler(
        workspace,
        OpenAICompatibleLLM(env_files=default_dotenv_paths(workspace.root)),
        embedder=embedding_from_env(workspace.root) if with_embedding else None,
        max_source_chars=max_source_chars,
    )


def _dotenv_user(workspace: Workspace) -> str:
    return (
        os.getenv("LLM_WIKI_USER")
        or dotenv_values(default_dotenv_paths(workspace.root)).get("LLM_WIKI_USER", "")
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-wiki-demo",
        description="Compile local text sources into an evidence-grounded Markdown Wiki.",
    )
    parser.add_argument("--version", action="version", version=f"llm-wiki-demo {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    init = commands.add_parser("init", help="create a local Wiki workspace")
    init.add_argument("workspace", type=Path)

    ingest = commands.add_parser("ingest", help="copy a file or text directory into sources/")
    ingest.add_argument("path", type=Path)
    ingest.add_argument("--name", required=True, help="stable source-set name")
    ingest.add_argument("--workspace", type=Path, default=Path("./demo-vault"))
    mode = ingest.add_mutually_exclusive_group()
    mode.add_argument("--sync", action="store_true", help="mirror the input directory and remove deleted files")
    mode.add_argument("--overwrite", action="store_true", help="replace matching imported files without pruning")
    ingest.add_argument("--json", action="store_true")

    compile_cmd = commands.add_parser("compile", help="build or incrementally update the Wiki")
    compile_cmd.add_argument("--workspace", type=Path, default=Path("./demo-vault"))
    compile_cmd.add_argument("--instruction", default="")
    compile_cmd.add_argument("--force-full", action="store_true", help="re-plan all current source-backed pages")
    compile_cmd.add_argument("--max-source-chars", type=int, default=DEFAULT_MAX_SOURCE_CHARS)
    compile_cmd.add_argument("--json", action="store_true")

    conflicts = commands.add_parser("conflicts", help="list detected or manually resolved conflicts")
    conflicts.add_argument("--workspace", type=Path, default=Path("./demo-vault"))
    conflicts.add_argument("--page", help="filter by workspace-relative Wiki page path")
    conflicts.add_argument("--json", action="store_true")

    resolve = commands.add_parser("resolve", help="confirm a human resolution for one conflict")
    resolve.add_argument("page", help="workspace-relative Wiki page path")
    resolve.add_argument("conflict_id")
    resolve.add_argument("--workspace", type=Path, default=Path("./demo-vault"))
    resolve.add_argument("--replacement", required=True, help="corrected complete sentence")
    resolve.add_argument("--user", default=None)
    resolve.add_argument("--json", action="store_true")

    status = commands.add_parser("status", help="show source, page and conflict counts")
    status.add_argument("--workspace", type=Path, default=Path("./demo-vault"))
    status.add_argument("--json", action="store_true")

    reindex = commands.add_parser("reindex", help="rebuild directory and page embeddings")
    reindex.add_argument("--workspace", type=Path, default=Path("./demo-vault"))
    reindex.add_argument("--json", action="store_true")

    find = commands.add_parser("find", help="semantically search L0, L1 and L2")
    find.add_argument("query")
    find.add_argument("--workspace", type=Path, default=Path("./demo-vault"))
    find.add_argument("--under", default="", help="limit results to a Wiki directory")
    find.add_argument("--level", default="0,1,2", help="comma-separated levels: 0,1,2")
    find.add_argument("--limit", type=int, default=10)
    find.add_argument("--json", action="store_true")

    serve = commands.add_parser("serve", help="launch the local web console")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8765)
    serve.add_argument("--no-browser", action="store_true")
    return parser


def _status(workspace: Workspace) -> dict[str, Any]:
    manifest = workspace.load_manifest()
    sources = workspace.load_sources()
    hashes = {source.source_id: source.sha256 for source in sources}
    baseline = manifest.get("compiled_source_hashes", {})
    pending = sorted(
        set(hashes) - set(baseline)
        | {source_id for source_id, digest in hashes.items() if baseline.get(source_id) != digest}
        | (set(baseline) - set(hashes))
    )
    conflicts = manifest.get("conflicts", {})
    raw_vector_state = manifest.get("vector_index", {})
    vector_state = dict(raw_vector_state) if isinstance(raw_vector_state, dict) else {}
    vector_state["stale"] = vector_state.get("stale", True) or not (
        workspace.meta_dir / INDEX_FILENAME
    ).is_file()
    return {
        "workspace": str(workspace.root),
        "source_files": len(sources),
        "source_chars": sum(len(source.content) for source in sources),
        "pending_source_changes": pending,
        "wiki_pages": len([path for path in workspace.page_paths() if path != "index.md"]),
        "semantic_directories": len(manifest.get("directories", {})),
        "vector_index": vector_state or {"stale": True, "record_count": 0},
        "vector_index_file": str(workspace.meta_dir / INDEX_FILENAME),
        "unfixed_conflicts": sum(item["record"]["state"] == "unfixed" for item in conflicts.values()),
        "last_run": manifest.get("last_run"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "serve":
            from .webapp import run_server

            run_server(host=args.host, port=args.port, open_browser=not args.no_browser)
            return 0
        if args.command == "init":
            workspace = Workspace(args.workspace)
            workspace.initialize()
            _emit({"workspace": str(workspace.root), "status": "initialized"}, as_json=False)
            return 0

        workspace = Workspace(getattr(args, "workspace", Path("./demo-vault")))
        workspace.require_initialized()
        if args.command == "ingest":
            with workspace.lock():
                report = workspace.ingest(args.path, args.name, sync=args.sync, overwrite=args.overwrite)
            _emit(report, as_json=args.json)
            return 0
        if args.command == "compile":
            result = _compiler(workspace, args.max_source_chars).compile(
                args.instruction, force_full=args.force_full
            )
            _emit(result.to_dict(), as_json=args.json)
            return 0
        if args.command == "conflicts":
            values = _compiler(workspace, with_embedding=False).list_conflicts(args.page)
            _emit(values, as_json=args.json)
            return 0
        if args.command == "resolve":
            result = _compiler(workspace).resolve(
                args.conflict_id,
                args.replacement,
                args.user or _dotenv_user(workspace),
                page_filter=args.page,
            )
            _emit(result, as_json=args.json)
            return 0
        if args.command == "status":
            _emit(_status(workspace), as_json=args.json)
            return 0
        if args.command == "reindex":
            _emit(_compiler(workspace).reindex(), as_json=args.json)
            return 0
        if args.command == "find":
            try:
                levels = {int(item.strip()) for item in args.level.split(",") if item.strip()}
            except ValueError as exc:
                raise DemoError("--level must be a comma-separated selection of 0, 1 and 2") from exc
            embedder = embedding_from_env(workspace.root)
            if embedder is None:
                raise DemoError("embedding is not configured; set LLM_WIKI_EMBEDDING_MODEL")
            values = find_wiki(
                workspace,
                embedder,
                args.query,
                under=args.under,
                levels=levels,
                limit=args.limit,
            )
            _emit(values, as_json=args.json)
            return 0
    except DemoError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("cancelled", file=sys.stderr)
        return 130
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

