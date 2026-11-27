from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from llm_wiki_demo.compiler import Compiler, _group_claims
from llm_wiki_demo.errors import EmbeddingError, TransactionError, ValidationError
from llm_wiki_demo.models import Source
from llm_wiki_demo.wiki_format import parse_page, serialize_page
from llm_wiki_demo.models import RenderedPage
from llm_wiki_demo.workspace import Workspace, sha256_text
from llm_wiki_demo.writer import TransactionWriter
from llm_wiki_demo.wiki_format import validate_page_path
from llm_wiki_demo.llm import OpenAICompatibleLLM, dotenv_values, read_dotenv
from llm_wiki_demo.embedding import OpenAICompatibleEmbedding, embedding_from_env
from llm_wiki_demo.retrieval import find as find_wiki
from llm_wiki_demo.vector_index import INDEX_FILENAME


class FakeLLM:
    def __init__(self, claim_sets: dict[str, list[dict]] | None = None, *, find_conflict: bool = True):
        self.claim_sets = claim_sets or {}
        self.find_conflict = find_conflict
        self.calls: list[tuple[str, str]] = []

    def complete_json(self, system: str, user: str) -> dict:
        data = json.loads(user)
        self.calls.append((system, user))
        if system.startswith("Extract only"):
            source_id = data["source_id"]
            return {"claims": self.claim_sets[source_id]}
        if system.startswith("Plan an evidence"):
            existing = [page for page in data["existing_pages"] if page["path"] != "index.md"]
            return {
                "scope": "Production export access and its security requirements.",
                "pages": [
                    {
                        "title": "Production Export",
                        "page_type": "entity",
                        "description": "Access rules for the production export endpoint.",
                        "source_ids": ["sources/policy/access-guide.md", "sources/policy/security-policy.md"],
                        "update_path": existing[0]["path"] if existing else None,
                        "related_paths": [],
                    }
                ],
            }
        if system.startswith("Draft a concise"):
            claims = data["claims"]
            token_ids = [claim["claim_id"] for claim in claims]
            return {
                "body_markdown": (
                    "# Production Export\n\n"
                    + claims[0]["statement"]
                    + ". "
                    + f"[[claim:{token_ids[0]}]]\n\n"
                    "The sources disagree about whether production exports require authentication. "
                    + " ".join(f"[[claim:{claim_id}]]" for claim_id in token_ids[1:])
                ),
                "claim_ids": token_ids,
            }
        if system.startswith("Find material contradictions"):
            groups = data["candidate_evidence_groups"]
            if not groups or not self.find_conflict:
                return {"conflicts": []}
            group = groups[0]
            return {
                "conflicts": [
                    {
                        "issue_key": group["issue_key"],
                        "match_text": "The sources disagree about whether production exports require authentication.",
                        "problem_description": "One source permits anonymous exports while the other requires authentication.",
                        "reason": "Both claims apply to the same production endpoint and all export requests.",
                        "severity": "high",
                        "conflict_type": "fact",
                    }
                ]
            }
        if system.startswith("Summarize one Wiki directory"):
            uri = data["directory_uri"]
            return {
                "abstract": f"Directory knowledge summary for {uri}.",
                "overview": "This directory organizes production export and authentication knowledge.",
            }
        raise AssertionError("unknown LLM prompt")


class FakeEmbedder:
    model = "fake-embedding-v1"

    def __init__(self):
        self.calls: list[list[str]] = []

    def embed(self, texts):
        self.calls.append(list(texts))
        terms = ("authentication", "export", "production", "entity", "wiki")
        return [
            [float(text.casefold().count(term)) for term in terms] + [1.0]
            for text in texts
        ]


def claim(claim_id: str, line: int, value: str, statement: str) -> dict:
    return {
        "claim_id": claim_id,
        "line_start": line,
        "line_end": line,
        "subject": "production export endpoint",
        "attribute": "authentication requirement",
        "scope": "production endpoint, all export requests, current policy",
        "value": value,
        "statement": statement,
    }


class WorkspaceTests(unittest.TestCase):
    def test_ingest_preserves_tree_and_sync_prunes(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            workspace = Workspace(base / "vault")
            workspace.initialize()
            source = base / "incoming"
            (source / "sub").mkdir(parents=True)
            (source / "sub" / "guide.md").write_text("first", encoding="utf-8")
            first = workspace.ingest(source, "docs")
            self.assertEqual(first["added"], ["sources/docs/sub/guide.md"])
            self.assertEqual(workspace.ingest(source, "docs")["unchanged"], ["sources/docs/sub/guide.md"])
            (source / "sub" / "guide.md").write_text("second", encoding="utf-8")
            with self.assertRaises(ValidationError):
                workspace.ingest(source, "docs")
            changed = workspace.ingest(source, "docs", overwrite=True)
            self.assertEqual(changed["changed"], ["sources/docs/sub/guide.md"])
            (source / "sub" / "guide.md").unlink()
            report = workspace.ingest(source, "docs", sync=True)
            self.assertEqual(report["removed"], ["sources/docs/sub/guide.md"])

    def test_source_limit_refuses_without_truncation(self):
        with tempfile.TemporaryDirectory() as temp:
            workspace = Workspace(temp)
            workspace.initialize()
            incoming = Path(temp).parent / (Path(temp).name + "-source.md")
            incoming.write_text("12345", encoding="utf-8")
            try:
                workspace.ingest(incoming, "set")
                with self.assertRaises(ValidationError):
                    workspace.load_sources(max_chars=4)
            finally:
                incoming.unlink(missing_ok=True)


class WikiFormatTests(unittest.TestCase):
    def test_roundtrip_frontmatter_and_conflict_trailer(self):
        sentence = "The sources disagree about whether production exports require authentication."
        from llm_wiki_demo.models import Conflict

        conflict = Conflict(
            match_text=sentence,
            problem_description="The two sources conflict.",
            reason="sources/a.md:L2 and sources/b.md:L2.",
            severity="high",
            state="unfixed",
            begin_time=10,
            fix_plan="",
            fix_time=None,
            resolution_basis="",
            conflict_type="fact",
            resolved_by="",
        )
        page = RenderedPage(
            path="entity/export.md",
            title="Export",
            page_type="entity",
            description="Export endpoint access.",
            tags=(),
            source_ids=("sources/a.md",),
            body=f"# Export\n\n{sentence}\n\n## Sources\n\n- [a](../../sources/a.md)",
            conflicts=(conflict,),
            extra_frontmatter={"owner": "team"},
        )
        text = serialize_page(page)
        metadata, body, records = parse_page(text)
        self.assertEqual(metadata["owner"], "team")
        self.assertIn(sentence, body)
        self.assertEqual(records[0].state, "unfixed")

    def test_conflict_footer_rejects_non_unique_anchor(self):
        with self.assertRaises(ValidationError):
            parse_page("---\ntype: entity\ntitle: x\ndescription: y\n---\n\n# x\n\n<!-- CONFLICTS_CONTENT\n{bad\n-->")

    def test_path_traversal_is_rejected(self):
        with self.assertRaises(ValidationError):
            validate_page_path("entity/../../outside.md", "entity")

    def test_empty_claim_scope_is_normalized(self):
        from llm_wiki_demo.wiki_format import parse_source_claims

        source = Source(
            source_id="sources/set/a.md",
            path="sources/set/a.md",
            content="A claim is stated here.\n",
            sha256="x",
            line_count=1,
        )
        value = {
            "claims": [
                {
                    "claim_id": "c2",
                    "line_start": 1,
                    "line_end": 1,
                    "subject": "claim",
                    "attribute": "status",
                    "scope": "",
                    "value": "stated",
                    "statement": "A claim is stated here",
                }
            ]
        }
        parsed = parse_source_claims(value, source)
        self.assertEqual(parsed[0]["scope"], "unspecified")

    def test_paraphrased_claim_statement_is_replaced_by_cited_source_text(self):
        from llm_wiki_demo.wiki_format import parse_source_claims

        evidence = "治疗原则为**辛温解表、宣肺散寒**，宜早用、并注意保暖助其微汗。"
        source = Source(
            source_id="sources/cold/风寒感冒.md",
            path="sources/cold/风寒感冒.md",
            content=f"## 用药\n\n{evidence}\n",
            sha256="x",
            line_count=3,
        )
        value = {
            "claims": [
                {
                    "claim_id": "c27",
                    "line_start": 3,
                    "line_end": 3,
                    "subject": "风寒感冒",
                    "attribute": "治疗原则",
                    "scope": "",
                    "value": "辛温解表、宣肺散寒",
                    "statement": "治疗时应该辛温解表并宣肺散寒",
                }
            ]
        }
        parsed = parse_source_claims(value, source)
        self.assertEqual(parsed[0]["statement"], evidence)
        self.assertEqual(parsed[0]["scope"], "unspecified")

    def test_claim_cannot_cite_blank_lines(self):
        from llm_wiki_demo.wiki_format import parse_source_claims

        source = Source(
            source_id="sources/set/a.md",
            path="sources/set/a.md",
            content="heading\n\n",
            sha256="x",
            line_count=2,
        )
        value = {
            "claims": [
                {
                    "claim_id": "c1",
                    "line_start": 2,
                    "line_end": 2,
                    "subject": "x",
                    "attribute": "y",
                    "scope": "",
                    "value": "z",
                    "statement": "invented",
                }
            ]
        }
        with self.assertRaisesRegex(ValidationError, "cites only blank lines"):
            parse_source_claims(value, source)

    def test_draft_body_tokens_override_mismatched_claim_ids_list(self):
        from llm_wiki_demo.wiki_format import validate_draft

        body, selected = validate_draft(
            {
                "body_markdown": "# 风寒感冒\n\n治疗原则见来源。[[claim:c27]]",
                "claim_ids": ["c1", "c27", "c99"],
            },
            "风寒感冒",
        )
        self.assertIn("[[claim:c27]]", body)
        self.assertEqual(selected, ["c27"])

    def test_draft_body_token_missing_from_claim_ids_is_still_selected(self):
        from llm_wiki_demo.wiki_format import validate_draft

        _, selected = validate_draft(
            {
                "body_markdown": "# 风寒感冒\n\n治疗原则见来源。[[claim:c27]]",
                "claim_ids": [],
            },
            "风寒感冒",
        )
        self.assertEqual(selected, ["c27"])

    def test_draft_without_body_citations_is_rejected(self):
        from llm_wiki_demo.wiki_format import validate_draft

        with self.assertRaisesRegex(ValidationError, "must cite at least one claim token"):
            validate_draft(
                {
                    "body_markdown": "# 风寒感冒\n\n没有来源引用。",
                    "claim_ids": ["c27"],
                },
                "风寒感冒",
            )

    def test_claims_with_different_or_unknown_scopes_remain_detector_candidates(self):
        first = {
            "claim_id": "a",
            "source_id": "sources/a.md",
            "subject": "export",
            "attribute": "authentication",
            "scope": "unspecified",
            "value": "not required",
        }
        second = {
            "claim_id": "b",
            "source_id": "sources/b.md",
            "subject": "export",
            "attribute": "authentication",
            "scope": "production only",
            "value": "required",
        }
        groups = _group_claims([first, second])
        self.assertEqual(len(groups), 1)
        self.assertEqual({item["claim_id"] for item in groups[0]["claims"]}, {"a", "b"})


class DotenvTests(unittest.TestCase):
    def test_read_dotenv_supports_comments_quotes_and_export(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / ".env"
            path.write_text(
                "# comment\nexport OPENAI_MODEL=demo-model\n"
                "OPENAI_API_KEY='secret value'\n"
                'OPENAI_BASE_URL="https://example.test/v1" # service\n',
                encoding="utf-8",
            )
            values = read_dotenv(path)
            self.assertEqual(values["OPENAI_MODEL"], "demo-model")
            self.assertEqual(values["OPENAI_API_KEY"], "secret value")
            self.assertEqual(values["OPENAI_BASE_URL"], "https://example.test/v1")

    def test_first_dotenv_file_wins_and_environment_has_priority(self):
        with tempfile.TemporaryDirectory() as temp:
            first = Path(temp) / "first.env"
            second = Path(temp) / "second.env"
            first.write_text("OPENAI_MODEL=first\nOPENAI_API_KEY=file-key\n", encoding="utf-8")
            second.write_text("OPENAI_MODEL=second\nOPENAI_BASE_URL=https://second.test/v1\n", encoding="utf-8")
            self.assertEqual(dotenv_values((first, second))["OPENAI_MODEL"], "first")
            with patch.dict(os.environ, {"OPENAI_MODEL": "system"}, clear=False):
                llm = OpenAICompatibleLLM(env_files=(first, second))
            self.assertEqual(llm.model, "system")
            self.assertEqual(llm.api_key, "file-key")
            self.assertEqual(llm.base_url, "https://second.test/v1")

    def test_embedding_batch_size_is_loaded_from_dotenv(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / ".env"
            path.write_text(
                "LLM_WIKI_EMBEDDING_MODEL=embed-model\n"
                "LLM_WIKI_EMBEDDING_API_KEY=test-key\n"
                "LLM_WIKI_EMBEDDING_BATCH_SIZE=7\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {}, clear=True):
                client = embedding_from_env(env_files=(path,))
            self.assertIsNotNone(client)
            self.assertEqual(client.batch_size, 7)

    def test_embedding_batch_size_environment_wins_and_default_is_twenty(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / ".env"
            path.write_text(
                "LLM_WIKI_EMBEDDING_MODEL=embed-model\n"
                "LLM_WIKI_EMBEDDING_API_KEY=test-key\n"
                "LLM_WIKI_EMBEDDING_BATCH_SIZE=7\n",
                encoding="utf-8",
            )
            with patch.dict(
                os.environ,
                {"LLM_WIKI_EMBEDDING_BATCH_SIZE": "3"},
                clear=True,
            ):
                configured = embedding_from_env(env_files=(path,))
            self.assertEqual(configured.batch_size, 3)

            path.write_text(
                "LLM_WIKI_EMBEDDING_MODEL=embed-model\n"
                "LLM_WIKI_EMBEDDING_API_KEY=test-key\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {}, clear=True):
                defaulted = embedding_from_env(env_files=(path,))
            self.assertEqual(defaulted.batch_size, 20)

    def test_invalid_embedding_batch_size_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / ".env"
            for value in ("0", "not-a-number"):
                path.write_text(
                    "LLM_WIKI_EMBEDDING_MODEL=embed-model\n"
                    "LLM_WIKI_EMBEDDING_API_KEY=test-key\n"
                    f"LLM_WIKI_EMBEDDING_BATCH_SIZE={value}\n",
                    encoding="utf-8",
                )
                with self.subTest(value=value), patch.dict(os.environ, {}, clear=True):
                    with self.assertRaisesRegex(EmbeddingError, "positive integer"):
                        embedding_from_env(env_files=(path,))


class EmbeddingClientTests(unittest.TestCase):
    def test_default_batch_size_splits_requests_at_twenty(self):
        request_sizes: list[int] = []

        class Response:
            def __init__(self, payload):
                self.payload = payload

            def __enter__(self):
                return self

            def __exit__(self, *_):
                return False

            def read(self):
                return json.dumps(self.payload).encode("utf-8")

        def respond(request, timeout):
            inputs = json.loads(request.data.decode("utf-8"))["input"]
            request_sizes.append(len(inputs))
            return Response(
                {
                    "data": [
                        {"index": index, "embedding": [float(index), 1.0]}
                        for index, _ in enumerate(inputs)
                    ]
                }
            )

        client = OpenAICompatibleEmbedding(
            base_url="https://embedding.test/v1",
            api_key="test-key",
            model="embed-model",
        )
        with patch("llm_wiki_demo.embedding.urllib.request.urlopen", side_effect=respond):
            vectors = client.embed([f"text-{index}" for index in range(45)])
        self.assertEqual(request_sizes, [20, 20, 5])
        self.assertEqual(len(vectors), 45)


class CompilerTests(unittest.TestCase):
    def _workspace(self, root: Path) -> tuple[Workspace, dict[str, list[dict]]]:
        workspace = Workspace(root)
        workspace.initialize()
        inputs = root.parent / (root.name + "-inputs")
        inputs.mkdir()
        docs = {
            "access-guide.md": "# Access\nAnonymous exports are permitted for the production endpoint.\n",
            "security-policy.md": "# Security\nEvery user must authenticate for the production endpoint.\n",
        }
        for name, content in docs.items():
            (inputs / name).write_text(content, encoding="utf-8")
        workspace.ingest(inputs, "policy")
        source_paths = ["sources/policy/access-guide.md", "sources/policy/security-policy.md"]
        claims = {
            source_paths[0]: [claim("c1", 2, "anonymous allowed", "Anonymous exports are permitted")],
            source_paths[1]: [claim("c1", 2, "authentication required", "Every user must authenticate")],
        }
        return workspace, claims

    def test_compile_detects_conflict_resolves_and_noops(self):
        with tempfile.TemporaryDirectory() as temp:
            workspace, claims = self._workspace(Path(temp) / "vault")
            llm = FakeLLM(claims)
            compiler = Compiler(workspace, llm)
            result = compiler.compile()
            self.assertIn("index.md", result.created)
            self.assertIn("entity/production-export.md", result.created)
            self.assertIn(".abstract.md", result.created)
            self.assertIn(".overview.md", result.created)
            self.assertIn("entity/.abstract.md", result.created)
            self.assertIn("entity/.overview.md", result.created)
            self.assertNotIn(".abstract.md", workspace.page_paths())
            self.assertEqual(set(workspace.load_manifest()["directories"]), {"/", "entity"})
            abstract = workspace.path("entity/.abstract.md").read_text(encoding="utf-8").split("---", 2)[-1].strip()
            overview = workspace.path("entity/.overview.md").read_text(encoding="utf-8")
            self.assertIn(abstract, overview)
            self.assertEqual(len(result.conflicts), 1)
            conflict = result.conflicts[0]
            page = workspace.path("entity/production-export.md").read_text(encoding="utf-8")
            self.assertIn("CONFLICTS_CONTENT", page)
            resolved = compiler.resolve(
                conflict["id"],
                "Production exports require an authenticated user.",
                "tester",
                page_filter="entity/production-export.md",
            )
            self.assertEqual(resolved["record"]["state"], "fixed")
            self.assertEqual(resolved["record"]["resolution_basis"], "人工修复")
            self.assertEqual(compiler.list_conflicts()[0]["record"]["state"], "fixed")
            before_calls = len(llm.calls)
            no_change = compiler.compile()
            self.assertEqual(no_change.run_id, "no_changes")
            self.assertEqual(len(llm.calls), before_calls)

    def test_compile_builds_searchable_l0_l1_l2_index(self):
        with tempfile.TemporaryDirectory() as temp:
            workspace, claims = self._workspace(Path(temp) / "vault")
            llm = FakeLLM(claims, find_conflict=False)
            embedder = FakeEmbedder()
            compiler = Compiler(workspace, llm, embedder=embedder)
            compiler.compile()

            index_path = workspace.meta_dir / INDEX_FILENAME
            self.assertTrue(index_path.is_file())
            state = workspace.load_manifest()["vector_index"]
            self.assertFalse(state["stale"])
            self.assertEqual(state["model"], embedder.model)
            self.assertGreaterEqual(state["record_count"], 5)

            results = find_wiki(
                workspace,
                embedder,
                "production export authentication",
                under="entity",
                levels={2},
                limit=5,
            )
            self.assertTrue(results)
            self.assertTrue(all(item["level"] == 2 for item in results))
            self.assertEqual(results[0]["path"], "entity/production-export.md")

            before_llm = len(llm.calls)
            before_embedding = len(embedder.calls)
            no_change = compiler.compile()
            self.assertEqual(no_change.run_id, "no_changes")
            self.assertEqual(len(llm.calls), before_llm)
            self.assertEqual(len(embedder.calls), before_embedding)

    def test_compile_without_embedding_marks_index_stale(self):
        with tempfile.TemporaryDirectory() as temp:
            workspace, claims = self._workspace(Path(temp) / "vault")
            llm = FakeLLM(claims, find_conflict=False)
            Compiler(workspace, llm).compile()
            state = workspace.load_manifest()["vector_index"]
            self.assertTrue(state["stale"])
            self.assertFalse((workspace.meta_dir / INDEX_FILENAME).exists())

            before_llm = len(llm.calls)
            embedder = FakeEmbedder()
            rebuilt = Compiler(workspace, llm, embedder=embedder).reindex()
            self.assertFalse(rebuilt["vector_index"]["stale"])
            self.assertTrue((workspace.meta_dir / INDEX_FILENAME).is_file())
            self.assertEqual(len(llm.calls), before_llm)

    def test_existing_workspace_gets_sidecars_without_replanning_pages(self):
        with tempfile.TemporaryDirectory() as temp:
            workspace, claims = self._workspace(Path(temp) / "vault")
            llm = FakeLLM(claims, find_conflict=False)
            compiler = Compiler(workspace, llm)
            compiler.compile()
            manifest = workspace.load_manifest()
            workspace.path(".abstract.md").unlink()
            manifest["directories"] = {}
            workspace.save_manifest(manifest)

            before_page_calls = sum(
                not system.startswith("Summarize one Wiki directory")
                for system, _ in llm.calls
            )
            refreshed = compiler.compile()
            after_page_calls = sum(
                not system.startswith("Summarize one Wiki directory")
                for system, _ in llm.calls
            )
            self.assertTrue(workspace.path(".abstract.md").is_file())
            self.assertTrue(refreshed.run_id.startswith("refresh_"))
            self.assertEqual(before_page_calls, after_page_calls)

    def test_resolve_one_of_two_conflicts_on_same_sentence(self):
        with tempfile.TemporaryDirectory() as temp:
            workspace, claims = self._workspace(Path(temp) / "vault")
            llm = FakeLLM(claims)
            compiler = Compiler(workspace, llm)
            compiler.compile()
            manifest = workspace.load_manifest()
            first_id = next(iter(manifest["conflicts"]))
            first = manifest["conflicts"][first_id]
            second_id = "cf_secondary"
            second_record = dict(first["record"])
            second_record["problem_description"] = "A second independent issue affects this same sentence."
            second_record["reason"] = "Independent evidence review identified another issue."
            manifest["conflicts"][second_id] = {
                "page_path": first["page_path"],
                "issue_key": "secondary",
                "record": second_record,
            }
            workspace.save_manifest(manifest)
            page_path = first["page_path"]
            page_file = workspace.path(page_path)
            text = page_file.read_text(encoding="utf-8")
            from llm_wiki_demo.wiki_format import parse_page, serialize_page
            from llm_wiki_demo.models import RenderedPage

            metadata, body, conflicts = parse_page(text)
            duplicate = type(conflicts[0]).from_dict(second_record)
            rewritten = RenderedPage(
                path=page_path,
                title=metadata["title"],
                page_type=metadata["type"],
                description=metadata["description"],
                tags=(),
                source_ids=tuple(metadata["source_ids"]),
                body=body,
                conflicts=tuple([*conflicts, duplicate]),
            )
            page_file.write_text(serialize_page(rewritten), encoding="utf-8")
            manifest["pages"][page_path]["sha256"] = sha256_text(page_file.read_text(encoding="utf-8"))
            workspace.save_manifest(manifest)

            compiler.resolve(first_id, "Exports must use an authenticated account.", "tester")
            values = {item["id"]: item["record"] for item in compiler.list_conflicts()}
            self.assertEqual(values[first_id]["state"], "fixed")
            self.assertEqual(values[second_id]["state"], "unfixed")
            _, body_after, footer = parse_page(page_file.read_text(encoding="utf-8"))
            self.assertIn("Exports must use an authenticated account.", body_after)
            self.assertEqual(sum(item.state == "unfixed" for item in footer), 1)

    def test_update_changes_affected_page_and_keeps_index(self):
        with tempfile.TemporaryDirectory() as temp:
            workspace, claims = self._workspace(Path(temp) / "vault")
            llm = FakeLLM(claims, find_conflict=False)
            compiler = Compiler(workspace, llm)
            first = compiler.compile()
            page_path = workspace.path("sources/policy/access-guide.md")
            page_path.write_text("# Access\nAnonymous exports are allowed only in a test environment.\n", encoding="utf-8")
            workspace.ingest(page_path, "policy", overwrite=True)
            llm.claim_sets["sources/policy/access-guide.md"] = [
                claim("c2", 2, "anonymous test only", "Anonymous exports are allowed")
            ]
            second = compiler.compile()
            self.assertIn("entity/production-export.md", second.updated)
            self.assertNotEqual(first.run_id, second.run_id)

    def test_invalid_model_output_does_not_advance_baseline(self):
        class InvalidDraftLLM(FakeLLM):
            def complete_json(self, system: str, user: str) -> dict:
                if system.startswith("Draft a concise"):
                    return {"body_markdown": "not a valid page", "claim_ids": []}
                return super().complete_json(system, user)

        with tempfile.TemporaryDirectory() as temp:
            workspace, claims = self._workspace(Path(temp) / "vault")
            manifest_before = workspace.load_manifest()
            with self.assertRaises(ValidationError):
                Compiler(workspace, InvalidDraftLLM(claims)).compile()
            manifest_after = workspace.load_manifest()
            self.assertEqual(manifest_before["compiled_source_hashes"], manifest_after["compiled_source_hashes"])
            self.assertEqual(workspace.page_paths(), [])

    def test_invalid_directory_summary_does_not_commit_pages(self):
        class InvalidDirectoryLLM(FakeLLM):
            def complete_json(self, system: str, user: str) -> dict:
                if system.startswith("Summarize one Wiki directory"):
                    return {"unexpected": "value"}
                return super().complete_json(system, user)

        with tempfile.TemporaryDirectory() as temp:
            workspace, claims = self._workspace(Path(temp) / "vault")
            before = workspace.load_manifest()
            with self.assertRaisesRegex(ValidationError, "directory summary"):
                Compiler(workspace, InvalidDirectoryLLM(claims)).compile()
            after = workspace.load_manifest()
            self.assertEqual(before["compiled_source_hashes"], after["compiled_source_hashes"])
            self.assertEqual(workspace.page_paths(), [])
            self.assertFalse(workspace.path(".abstract.md").exists())

    def test_embedding_failure_does_not_commit_pages_or_baseline(self):
        class FailingEmbedder(FakeEmbedder):
            def embed(self, texts):
                raise EmbeddingError("injected embedding failure")

        with tempfile.TemporaryDirectory() as temp:
            workspace, claims = self._workspace(Path(temp) / "vault")
            before = workspace.load_manifest()
            with self.assertRaisesRegex(EmbeddingError, "injected"):
                Compiler(
                    workspace,
                    FakeLLM(claims, find_conflict=False),
                    embedder=FailingEmbedder(),
                ).compile()
            after = workspace.load_manifest()
            self.assertEqual(before["compiled_source_hashes"], after["compiled_source_hashes"])
            self.assertEqual(workspace.page_paths(), [])
            self.assertFalse((workspace.meta_dir / INDEX_FILENAME).exists())


class TransactionTests(unittest.TestCase):
    def test_mid_commit_failure_restores_replaced_files(self):
        with tempfile.TemporaryDirectory() as temp:
            workspace = Workspace(temp)
            workspace.initialize()
            workspace.path("entity/a.md").parent.mkdir(parents=True)
            workspace.path("entity/a.md").write_text("old-a", encoding="utf-8")
            workspace.path("entity/b.md").write_text("old-b", encoding="utf-8")
            original_replace = __import__("os").replace

            def fail_second(source, destination):
                if str(destination).endswith("entity\\b.md") or str(destination).endswith("entity/b.md"):
                    raise OSError("injected failure")
                return original_replace(source, destination)

            with patch("llm_wiki_demo.writer.os.replace", side_effect=fail_second):
                with self.assertRaises(TransactionError):
                    TransactionWriter(workspace).commit(
                        {"entity/a.md": "new-a", "entity/b.md": "new-b"},
                        workspace.load_manifest(),
                        "run_failure_test",
                    )
            self.assertEqual(workspace.path("entity/a.md").read_text(encoding="utf-8"), "old-a")
            self.assertEqual(workspace.path("entity/b.md").read_text(encoding="utf-8"), "old-b")

    def test_metadata_artifact_is_rolled_back_with_manifest_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            workspace = Workspace(temp)
            workspace.initialize()
            index = workspace.meta_dir / INDEX_FILENAME
            index.write_bytes(b"old-index")
            writer = TransactionWriter(workspace)
            with patch.object(workspace, "save_manifest", side_effect=OSError("injected failure")):
                with self.assertRaises(TransactionError):
                    writer.commit(
                        {},
                        workspace.load_manifest(),
                        "run_index_failure",
                        meta_files={INDEX_FILENAME: b"new-index"},
                    )
            self.assertEqual(index.read_bytes(), b"old-index")


if __name__ == "__main__":
    unittest.main()

