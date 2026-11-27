from __future__ import annotations

import hashlib
import json
import posixpath
import re
from pathlib import PurePosixPath
from typing import Any
from urllib.parse import quote

from .errors import ValidationError
from .models import Conflict, PAGE_TYPES, RenderedPage, Source
from .workspace import safe_relative_path

CONFLICT_BLOCK = re.compile(r"<!--\s*CONFLICTS_CONTENT\b(.*?)-->", re.DOTALL)
CONFLICT_START = re.compile(r"<!--\s*CONFLICTS_CONTENT\b")
CLAIM_TOKEN = re.compile(r"\[\[claim:([A-Za-z0-9_-]+)\]\]")
FRONTMATTER = re.compile(r"\A---\s*\r?\n(.*?)\r?\n---\s*(?:\r?\n|\Z)", re.DOTALL)
HUMAN_FIX_PLAN = "用户手动解决内容冲突，修正后的内容如正文所示"
HUMAN_RESOLUTION_BASIS = "人工修复"


def split_conflicts(content: str) -> tuple[str, list[Conflict]]:
    matches = list(CONFLICT_BLOCK.finditer(content))
    starts = list(CONFLICT_START.finditer(content))
    if len(matches) != len(starts):
        raise ValidationError("CONFLICTS_CONTENT comment is not closed")
    if not matches:
        return content.rstrip(), []
    if len(matches) != 1 or content[matches[0].end() :].strip():
        raise ValidationError("expected exactly one trailing CONFLICTS_CONTENT comment")
    try:
        raw = matches[0].group(1).strip()
        values = json.loads(f"[{raw}]" if raw else "[]")
        conflicts = [Conflict.from_dict(value) for value in values]
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        raise ValidationError(f"invalid CONFLICTS_CONTENT payload: {exc}") from exc
    body = content[: matches[0].start()].rstrip()
    for conflict in conflicts:
        if body.count(conflict.match_text) != 1:
            raise ValidationError(
                f"conflict anchor must appear exactly once in body: {conflict.match_text!r}"
            )
    return body, conflicts


def parse_page(content: str) -> tuple[dict[str, Any], str, list[Conflict]]:
    body_with_footer, conflicts = split_conflicts(content)
    match = FRONTMATTER.match(body_with_footer)
    if not match:
        raise ValidationError("Wiki page must begin with YAML frontmatter")
    metadata = parse_yaml(match.group(1))
    body = body_with_footer[match.end() :].strip()
    return metadata, body, conflicts


def slugify(title: str) -> str:
    value = title.strip().lower()
    value = re.sub(r"[^\w\-一-鿿]+", "-", value, flags=re.UNICODE).strip("-_")
    value = re.sub(r"-{2,}", "-", value)
    if not value:
        value = "page-" + hashlib.sha256(title.encode("utf-8")).hexdigest()[:10]
    return value[:96].rstrip("-_")


def validate_page_path(path: str, page_type: str) -> str:
    normalized = safe_relative_path(path)
    if normalized == "index.md" and page_type == "index":
        return normalized
    if page_type not in PAGE_TYPES - {"index"}:
        raise ValidationError(f"invalid knowledge page type: {page_type}")
    prefix = page_type + "/"
    if not normalized.startswith(prefix) or not normalized.lower().endswith(".md"):
        raise ValidationError(f"page path must be a Markdown file under {prefix}: {path}")
    return normalized


def parse_yaml(source: str) -> dict[str, Any]:
    """Parse the flat JSON-compatible YAML subset emitted by this demo.

    Existing pages may also use ordinary unquoted scalar strings. Nested mappings,
    block scalars, anchors and custom YAML tags are intentionally rejected.
    """
    result: dict[str, Any] = {}
    for number, raw_line in enumerate(source.splitlines(), 1):
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            continue
        if raw_line[:1].isspace():
            raise ValidationError(f"nested or multiline YAML is unsupported at frontmatter line {number}")
        match = re.fullmatch(r"([A-Za-z_][A-Za-z0-9_-]*):(?:\s*(.*))?", raw_line)
        if not match:
            raise ValidationError(f"invalid frontmatter line {number}")
        key, raw_value = match.group(1), (match.group(2) or "").strip()
        if key in result:
            raise ValidationError(f"duplicate frontmatter key: {key}")
        if not raw_value:
            value: Any = None
        else:
            try:
                value = json.loads(raw_value)
            except json.JSONDecodeError:
                if raw_value.startswith(("&", "*", "!", "|", ">")):
                    raise ValidationError(f"unsupported YAML value for {key}")
                value = raw_value
        result[key] = value
    return result


def render_yaml(metadata: dict[str, Any]) -> str:
    lines = []
    for key, value in metadata.items():
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_-]*", key):
            raise ValidationError(f"invalid frontmatter key: {key}")
        try:
            encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        except (TypeError, ValueError) as exc:
            raise ValidationError(f"frontmatter value for {key} is not JSON-compatible") from exc
        lines.append(f"{key}: {encoded}")
    return "\n".join(lines)


def relative_link(source_path: str, target_path: str) -> str:
    start = posixpath.dirname(source_path) or "."
    relative = posixpath.relpath(target_path, start)
    return quote(relative, safe="/._-#")


def render_claim_citations(body: str, page_path: str, claims: dict[str, dict[str, Any]]) -> tuple[str, list[str]]:
    used: list[str] = []

    def replace(match: re.Match[str]) -> str:
        claim_id = match.group(1)
        claim = claims.get(claim_id)
        if claim is None:
            raise ValidationError(f"draft references unknown claim id: {claim_id}")
        source_id = claim["source_id"]
        source_path = safe_relative_path(source_id)
        link = relative_link(page_path, source_path)
        label = f"{source_path}:L{claim['line_start']}-L{claim['line_end']}"
        used.append(claim_id)
        return f"[{label}]({link})"

    rendered = CLAIM_TOKEN.sub(replace, body)
    if "[[claim:" in rendered:
        raise ValidationError("malformed source citation token in draft")
    if not used:
        raise ValidationError("every Wiki page must cite at least one extracted source claim")
    return rendered, list(dict.fromkeys(used))


def append_sources(
    body: str,
    page_path: str,
    claim_ids: list[str],
    claims: dict[str, dict[str, Any]],
) -> str:
    sources: dict[str, str] = {}
    for claim_id in claim_ids:
        claim = claims[claim_id]
        path = claim["source_id"]
        link_label = f"{path}:L{claim['line_start']}-L{claim['line_end']}"
        sources[link_label] = relative_link(page_path, path)
    lines = ["## Sources", ""]
    for label, path in sorted(sources.items()):
        lines.append(f"- [{label}]({path})")
    return body.rstrip() + "\n\n" + "\n".join(lines)


def append_related_pages(body: str, page_path: str, related: list[str], valid_paths: set[str]) -> str:
    targets: list[str] = []
    for target in related:
        normalized = safe_relative_path(target)
        if normalized == page_path or normalized not in valid_paths:
            raise ValidationError(f"related page does not resolve to a Wiki page: {target}")
        if normalized not in targets:
            targets.append(normalized)
    if not targets:
        return body
    lines = ["## Related pages", ""]
    for target in targets:
        lines.append(f"- [{PurePosixPath(target).stem}]({relative_link(page_path, target)})")
    return body.rstrip() + "\n\n" + "\n".join(lines)


def serialize_page(page: RenderedPage) -> str:
    validate_page_path(page.path, page.page_type)
    if not page.title.strip() or not page.description.strip() or "\n" in page.description:
        raise ValidationError(f"invalid page metadata for {page.path}")
    if not re.search(rf"(?m)^# {re.escape(page.title)}\s*$", page.body):
        raise ValidationError(f"page {page.path} must contain an H1 matching title")
    metadata = {
        "type": page.page_type,
        "title": page.title,
        "description": page.description,
        **{
            key: value
            for key, value in page.extra_frontmatter.items()
            if key not in {"type", "title", "description", "tags", "source_ids"}
        },
        "source_ids": list(page.source_ids),
    }
    if page.tags:
        metadata["tags"] = list(page.tags)
    body = page.body.strip()
    seen: set[str] = set()
    for conflict in page.conflicts:
        conflict.validate()
        if body.count(conflict.match_text) != 1:
            raise ValidationError(f"conflict anchor must appear exactly once in {page.path}")
        seen.add(conflict.match_text)
    records = ",\n".join(
        json.dumps(conflict.to_dict(), ensure_ascii=False, separators=(",", ":"))
        for conflict in page.conflicts
    )
    trailer = f"<!-- CONFLICTS_CONTENT\n{records}\n-->"
    return f"---\n{render_yaml(metadata)}\n---\n\n{body}\n\n{trailer}\n"


def parse_source_claims(value: Any, source: Source) -> list[dict[str, Any]]:
    if not isinstance(value, dict) or not isinstance(value.get("claims"), list):
        raise ValidationError(f"claim extraction for {source.path} must return a claims array")
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, raw in enumerate(value["claims"]):
        if not isinstance(raw, dict):
            raise ValidationError(f"claim {index} in {source.path} is not an object")
        required = {"claim_id", "line_start", "line_end", "subject", "attribute", "scope", "value", "statement"}
        if set(raw) != required:
            raise ValidationError(f"claim {index} in {source.path} has unexpected fields")
        claim_id = raw["claim_id"]
        start, end = raw["line_start"], raw["line_end"]
        if not isinstance(claim_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", claim_id):
            raise ValidationError(f"invalid claim id in {source.path}")
        if claim_id in seen:
            raise ValidationError(f"duplicate claim id in {source.path}: {claim_id}")
        if not isinstance(start, int) or not isinstance(end, int) or start < 1 or end < start or end > max(1, source.line_count):
            raise ValidationError(f"invalid claim line range in {source.path}: {start}-{end}")
        for field in ("subject", "attribute", "value", "statement"):
            if not isinstance(raw[field], str) or not raw[field].strip():
                raise ValidationError(f"claim {claim_id} has empty {field}")
        if not isinstance(raw["scope"], str):
            raise ValidationError(f"claim {claim_id} scope must be text")
        lines = source.content.splitlines()
        cited_lines = lines[start - 1 : end]
        evidence_excerpt = "\n".join(line.strip() for line in cited_lines).strip()
        if not evidence_excerpt:
            raise ValidationError(
                f"claim {claim_id} cites only blank lines {start}-{end} in {source.path}"
            )
        item = dict(raw)
        statement = raw["statement"].strip()
        if statement.casefold() not in evidence_excerpt.casefold():
            # The model selected a valid evidence range but paraphrased its statement.
            # Downstream drafting must see source text, not an unverified paraphrase.
            item["statement"] = evidence_excerpt
        item["scope"] = raw["scope"].strip() or "unspecified"
        item["source_id"] = source.source_id
        seen.add(claim_id)
        result.append(item)
    return result


def validate_plan(value: Any, source_ids: set[str], existing_paths: set[str]) -> tuple[str, list[dict[str, Any]]]:
    if not isinstance(value, dict) or not isinstance(value.get("scope"), str) or not isinstance(value.get("pages"), list):
        raise ValidationError("planner response must contain scope and pages")
    plans: list[dict[str, Any]] = []
    paths: set[str] = set()
    for raw in value["pages"]:
        if not isinstance(raw, dict):
            raise ValidationError("each page plan must be an object")
        expected = {"title", "page_type", "description", "source_ids", "update_path", "related_paths"}
        if set(raw) != expected:
            raise ValidationError("page plan contains unexpected or missing fields")
        title, kind, description = raw["title"], raw["page_type"], raw["description"]
        if not all(isinstance(item, str) and item.strip() for item in (title, kind, description)):
            raise ValidationError("page plan title, page_type and description are required")
        if "\n" in description or kind not in PAGE_TYPES - {"index"}:
            raise ValidationError(f"invalid page type or description for {title}")
        page_sources = raw["source_ids"]
        if not isinstance(page_sources, list) or not page_sources or any(not isinstance(item, str) for item in page_sources):
            raise ValidationError(f"page plan {title} requires source_ids")
        if not set(page_sources) <= source_ids:
            raise ValidationError(f"page plan {title} references unknown source ids")
        update_path = raw["update_path"]
        if update_path is not None:
            if not isinstance(update_path, str) or update_path not in existing_paths:
                raise ValidationError(f"page plan {title} references unknown update_path")
            path = validate_page_path(update_path, kind)
        else:
            path = f"{kind}/{slugify(title)}.md"
            if path in existing_paths:
                raise ValidationError(f"new page path already exists; planner must match the existing page: {path}")
        if path in paths:
            raise ValidationError(f"duplicate planned page path: {path}")
        related = raw["related_paths"]
        if not isinstance(related, list) or any(not isinstance(item, str) for item in related):
            raise ValidationError(f"related_paths for {title} must be a string array")
        for target in related:
            safe_relative_path(target)
        item = dict(raw)
        item["path"] = path
        item["source_ids"] = list(dict.fromkeys(page_sources))
        paths.add(path)
        plans.append(item)
    return value["scope"].strip(), plans


def validate_draft(value: Any, title: str) -> tuple[str, list[str]]:
    if not isinstance(value, dict) or set(value) != {"body_markdown", "claim_ids"}:
        raise ValidationError(f"draft for {title} must contain body_markdown and claim_ids")
    body = value["body_markdown"]
    claim_ids = value["claim_ids"]
    if not isinstance(body, str) or not body.strip() or not isinstance(claim_ids, list):
        raise ValidationError(f"draft for {title} is empty or malformed")
    if any(not isinstance(item, str) for item in claim_ids):
        raise ValidationError(f"draft claim_ids for {title} must be strings")
    if re.search(r"(?m)^#{1,2}\s+Sources\s*$", body, re.IGNORECASE):
        raise ValidationError("draft body must not include a Sources heading; citations are rendered by the demo")
    if not re.search(rf"(?m)^# {re.escape(title)}\s*$", body):
        raise ValidationError(f"draft for {title} must include an H1 matching its title")
    # body_markdown is the durable content and therefore the source of truth for
    # citations. Models sometimes return an advisory claim_ids list containing
    # unused claims or omit IDs that are present in the body. The compiler still
    # validates every extracted body token against the page's assigned evidence.
    body_claim_ids = list(dict.fromkeys(CLAIM_TOKEN.findall(body)))
    if not body_claim_ids:
        raise ValidationError(f"draft for {title} must cite at least one claim token")
    return body.strip(), body_claim_ids


def conflict_id(page_path: str, issue_key: str, conflict_type: str) -> str:
    normalized = " ".join(issue_key.casefold().split())
    digest = hashlib.sha256(f"{page_path}\0{conflict_type}\0{normalized}".encode()).hexdigest()[:12]
    return "cf_" + digest


def validate_conflicts(value: Any, body: str, now: int) -> list[dict[str, Any]]:
    if not isinstance(value, dict) or set(value) != {"conflicts"} or not isinstance(value["conflicts"], list):
        raise ValidationError("conflict detector response must contain a conflicts array")
    output: list[dict[str, Any]] = []
    for raw in value["conflicts"]:
        if not isinstance(raw, dict):
            raise ValidationError("conflict item must be an object")
        expected = {
            "issue_key",
            "match_text",
            "problem_description",
            "reason",
            "severity",
            "conflict_type",
        }
        if set(raw) != expected:
            raise ValidationError("conflict detector returned unexpected fields")
        issue_key = raw["issue_key"]
        if not isinstance(issue_key, str) or not issue_key.strip():
            raise ValidationError("conflict issue_key is required")
        if body.count(raw["match_text"]) != 1:
            raise ValidationError("conflict match_text must be a unique complete sentence in the final body")
        record = Conflict(
            match_text=raw["match_text"],
            problem_description=raw["problem_description"],
            reason=raw["reason"],
            severity=raw["severity"],
            state="unfixed",
            begin_time=now,
            fix_plan="",
            fix_time=None,
            resolution_basis="",
            conflict_type=raw["conflict_type"],
            resolved_by="",
        )
        record.validate()
        output.append({"issue_key": issue_key, "record": record.to_dict()})
    return output

