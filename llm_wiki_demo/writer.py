from __future__ import annotations

import json
import os
import shutil
import uuid
from pathlib import Path
from typing import Any
import re

from .errors import TransactionError
from .workspace import Workspace


class TransactionWriter:
    def __init__(self, workspace: Workspace):
        self.workspace = workspace

    def commit(
        self,
        files: dict[str, str],
        manifest: dict[str, Any],
        run_id: str,
        *,
        meta_files: dict[str, bytes] | None = None,
    ) -> None:
        meta_files = meta_files or {}
        for name, content in meta_files.items():
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", name):
                raise TransactionError(f"unsafe metadata artifact name: {name}")
            if not isinstance(content, bytes):
                raise TransactionError(f"metadata artifact must be bytes: {name}")
        transaction_root = self.workspace.transactions_dir / run_id
        staged_root = transaction_root / "staged"
        backup_root = transaction_root / "backup"
        staged_root.mkdir(parents=True, exist_ok=False)
        backup_root.mkdir(parents=True, exist_ok=False)
        manifest_backup = self.workspace.manifest_path.read_bytes()
        targets: dict[str, tuple[Path, Path]] = {}
        replaced: list[str] = []
        try:
            for relative, content in files.items():
                destination = self.workspace.path(relative)
                staged = staged_root / Path(relative)
                staged.parent.mkdir(parents=True, exist_ok=True)
                staged.write_text(content, encoding="utf-8", newline="")
                if destination.exists():
                    backup = backup_root / Path(relative)
                    backup.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(destination, backup)
                targets[relative] = (destination, backup_root / Path(relative))
            for name, content in meta_files.items():
                key = f".llm-wiki/{name}"
                destination = self.workspace.meta_dir / name
                staged = staged_root / ".llm-wiki" / name
                staged.parent.mkdir(parents=True, exist_ok=True)
                staged.write_bytes(content)
                backup = backup_root / ".llm-wiki" / name
                if destination.exists():
                    backup.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(destination, backup)
                targets[key] = (destination, backup)
            for relative in sorted(files):
                destination = self.workspace.path(relative)
                staged = staged_root / Path(relative)
                destination.parent.mkdir(parents=True, exist_ok=True)
                os.replace(staged, destination)
                replaced.append(relative)
            for name in sorted(meta_files):
                key = f".llm-wiki/{name}"
                destination = self.workspace.meta_dir / name
                staged = staged_root / ".llm-wiki" / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                os.replace(staged, destination)
                replaced.append(key)
            self.workspace.save_manifest(manifest)
        except Exception as exc:
            restore_errors: list[str] = []
            for relative in reversed(replaced):
                destination, backup = targets[relative]
                try:
                    if backup.exists():
                        restore = destination.with_name(destination.name + f".{uuid.uuid4().hex}.restore")
                        shutil.copy2(backup, restore)
                        os.replace(restore, destination)
                    else:
                        destination.unlink(missing_ok=True)
                except OSError as restore_exc:
                    restore_errors.append(f"{relative}: {restore_exc}")
            try:
                temporary = self.workspace.manifest_path.with_suffix(".json.restore")
                temporary.write_bytes(manifest_backup)
                os.replace(temporary, self.workspace.manifest_path)
            except OSError as restore_exc:
                restore_errors.append(f"manifest: {restore_exc}")
            failure = {
                "run_id": run_id,
                "error": str(exc),
                "replaced": replaced,
                "restore_errors": restore_errors,
            }
            (transaction_root / "failure.json").write_text(
                json.dumps(failure, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            if restore_errors:
                raise TransactionError(
                    f"write failed and rollback was incomplete; inspect {transaction_root}: {restore_errors}"
                ) from exc
            raise TransactionError(f"write failed; prior Wiki content was restored: {exc}") from exc
        else:
            shutil.rmtree(transaction_root)

