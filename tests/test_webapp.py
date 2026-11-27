from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from llm_wiki_demo.errors import ValidationError
from llm_wiki_demo.webapp import WorkspaceWebService, create_server
from llm_wiki_demo.workspace import Workspace


class WebServiceTests(unittest.TestCase):
    def _workspace(self, root: Path, name: str = "wiki-one") -> Workspace:
        workspace = Workspace(root / name)
        workspace.initialize()
        workspace.path("concept").mkdir()
        workspace.path("concept/topic.md").write_text("# Topic\n", encoding="utf-8")
        workspace.path("concept/.abstract.md").write_text("---\nlevel: 0\n---\n\nSummary\n", encoding="utf-8")
        workspace.path("concept/.overview.md").write_text("---\nlevel: 1\n---\n\n# Overview\n", encoding="utf-8")
        workspace.path("sources/set").mkdir(parents=True)
        workspace.path("sources/set/input.md").write_text("Source\n", encoding="utf-8")
        return workspace

    def test_catalog_only_lists_direct_initialized_workspaces(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "workspace"
            root.mkdir()
            self._workspace(root)
            (root / "not-a-workspace").mkdir()
            outside = Workspace(Path(temp) / "outside")
            outside.initialize()

            service = WorkspaceWebService(root)
            catalog = service.list_workspaces()

            self.assertEqual([item["id"] for item in catalog["workspaces"]], ["wiki-one"])
            tree = catalog["workspaces"][0]["tree"]
            concept = next(item for item in tree if item["path"] == "concept")
            levels = {item["path"]: item["level"] for item in concept["children"]}
            self.assertEqual(levels["concept/.abstract.md"], "L0")
            self.assertEqual(levels["concept/.overview.md"], "L1")
            self.assertEqual(levels["concept/topic.md"], "L2")

    def test_init_is_confined_to_workspace_root(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "workspace"
            service = WorkspaceWebService(root)
            result = service.initialize({"name": "new-wiki"})
            self.assertEqual(result["workspace"], "new-wiki")
            self.assertTrue((root / "new-wiki" / ".llm-wiki" / "manifest.json").is_file())
            for value in ("../escape", "nested/wiki", ".hidden", "bad:name"):
                with self.subTest(value=value), self.assertRaises(ValidationError):
                    service.initialize({"name": value})

    def test_file_preview_rejects_internal_metadata(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "workspace"
            root.mkdir()
            self._workspace(root)
            service = WorkspaceWebService(root)
            preview = service.read_file("wiki-one", "concept/topic.md")
            self.assertEqual(preview["level"], "L2")
            with self.assertRaises(ValidationError):
                service.read_file("wiki-one", ".llm-wiki/manifest.json")


class WebHttpTests(unittest.TestCase):
    def test_static_console_and_json_api(self):
        with tempfile.TemporaryDirectory() as temp:
            service = WorkspaceWebService(Path(temp) / "workspace")
            server = create_server(host="127.0.0.1", port=0, service=service)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{server.server_address[1]}"
            try:
                with urllib.request.urlopen(base + "/", timeout=5) as response:
                    html = response.read().decode("utf-8")
                    self.assertIn("LLM Wiki Console", html)
                    self.assertIn("app.js", html)

                request = urllib.request.Request(
                    base + "/api/init",
                    data=json.dumps({"name": "http-wiki"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(request, timeout=5) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                    self.assertTrue(payload["ok"])

                with urllib.request.urlopen(base + "/api/workspaces", timeout=5) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                    self.assertEqual(payload["data"]["workspaces"][0]["id"], "http-wiki")
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
