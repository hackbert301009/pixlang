"""Editor API: language metadata, run feedback, files, error contract."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("flask")
from pixlang.editor import server as srv  # noqa: E402
from pixlang.editor.server import create_app  # noqa: E402

TOKEN = "test-token-123"


@pytest.fixture
def ws(tmp_path):
    root = tmp_path / "ws"
    root.mkdir()
    return root


@pytest.fixture
def app(ws):
    a = create_app(ws, token=TOKEN, run_timeout=5.0)
    a.config["TESTING"] = True
    return a


@pytest.fixture
def client(app):
    with app.test_client() as c:
        c.environ_base["HTTP_X_PIXLANG_TOKEN"] = TOKEN
        yield c


def _img(path: Path, shape=(30, 40, 3)):
    import cv2
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.full(shape, 90, dtype=np.uint8))
    return path


class TestLanguage:
    def test_language_payload(self, client):
        d = client.get("/api/language").get_json()
        from pixlang.parser.lexer import KEYWORDS
        assert set(d["keywords"]) == set(KEYWORDS)
        cmds = {c["name"]: c for c in d["commands"]}
        assert "LOAD" in cmds
        for f in ("usage", "params", "category", "summary", "doc"):
            assert f in cmds["RESIZE"]
        assert cmds["RESIZE"]["usage"].startswith("RESIZE")
        assert "==" in d["operators"]

    def test_usage_has_no_description(self, client):
        for c in client.get("/api/language").get_json()["commands"]:
            assert " — " not in c["usage"], c["name"]

    def test_commands_example_is_runnable_usage(self, client):
        cmds = {c["name"]: c for c in client.get("/api/commands").get_json()["commands"]}
        assert cmds["GRAYSCALE"]["example"] == "GRAYSCALE"
        assert "—" not in cmds["LOAD"]["example"]


class TestRunFeedback:
    def test_parse_error_line(self, client):
        d = client.post("/api/run", json={"code": 'LOAD "a.png"\nGRAYSCALE\nSET 5 5\n'}).get_json()
        assert d["error_info"]["kind"] == "syntax"
        assert d["error_info"]["line"] == 3
        assert d["error_info"]["col"] >= 1

    def test_lint_parse_error_has_line(self, client):
        d = client.post("/api/lint", json={"code": "GRAYSCALE\nIF $$$\n"}).get_json()
        assert d["issues"][0]["line"] == 2

    def test_runtime_error_partial_image(self, client, ws):
        _img(ws / "in.png")
        code = 'LOAD "in.png"\nGRAYSCALE\nLOAD "missing.png"\nSAVE "x.png"\n'
        d = client.post("/api/run", json={"code": code, "path": "p.pxl"}).get_json()
        assert d["ok"] is False
        assert d["error_info"]["kind"] == "runtime"
        assert d["error_info"]["line"] == 3
        assert d["partial"] is True
        assert d["image"]["width"] == 40
        assert 1 in d["visited_lines"] and 4 not in d["visited_lines"]

    def test_relative_paths_resolve_against_file_dir(self, client, ws):
        _img(ws / "sub" / "in.png")
        code = 'LOAD "in.png"\nSAVE "out/res.png"\n'
        d = client.post("/api/run", json={"code": code, "path": "sub/p.pxl"}).get_json()
        assert d["error"] is None, d["error"]
        assert (ws / "sub" / "out" / "res.png").exists()

    def test_result_images_served(self, client, ws):
        _img(ws / "in.png")
        code = 'LOAD "in.png"\nCHECKPOINT "a"\nGRAYSCALE\n'
        d = client.post("/api/run", json={"code": code}).get_json()
        assert d["before"]["channels"] == 3
        assert d["image"]["channels"] == 1
        assert d["checkpoints"][0]["name"] == "a"
        r = client.get(d["image"]["url"])
        assert r.status_code == 200 and r.data[:4] == b"\x89PNG"
        r = client.get(d["checkpoints"][0]["thumb_url"])
        assert r.status_code == 200
        assert client.get("/api/result/" + "0" * 32 + "/final.png").status_code == 404

    def test_line_times(self, client, ws):
        _img(ws / "in.png")
        d = client.post("/api/run", json={"code": 'LOAD "in.png"\n\nBLUR 3\n'}).get_json()
        lt = d["stats"]["line_times"]
        assert lt["3"]["name"] == "BLUR" and lt["3"]["count"] == 1

    def test_default_template_runs(self, client, ws):
        code = client.post("/api/template", json={"path": "new/pipe.pxl"}).get_json()["code"]
        d = client.post("/api/run", json={"code": code, "path": "new/pipe.pxl"}).get_json()
        if not srv.SAMPLE_IMAGE.exists():
            pytest.skip("sample image not bundled")
        assert d["error"] is None, d["error"]
        assert (ws / "new" / "out" / "result.png").exists()


class TestFiles:
    def test_save_list_read(self, client, ws):
        r = client.post("/api/files/save", json={"path": "a/b.pxl", "code": "GRAYSCALE\n"})
        assert r.get_json()["path"] == "a/b.pxl"
        files = client.get("/api/files").get_json()["files"]
        assert [f["path"] for f in files] == ["a/b.pxl"]
        d = client.post("/api/files/read", json={"path": "a/b.pxl"}).get_json()
        assert d["code"] == "GRAYSCALE\n"

    def test_a_file_with_windows_line_endings_is_read_with_lf(self, client, ws):
        (Path(ws) / "crlf.pxl").write_bytes(b"A\r\nB\rC\n")
        d = client.post("/api/files/read", json={"path": "crlf.pxl"}).get_json()
        assert d["code"] == "A\nB\nC\n"

    def test_create_refuses_overwrite(self, client):
        client.post("/api/files/save", json={"path": "x.pxl", "code": "A"})
        r = client.post("/api/files/save", json={"path": "x.pxl", "code": "B", "create": True})
        assert r.status_code == 409


class TestErrorInfoContract:
    def test_uses_attributes_when_present(self):
        class PixSyntaxError(SyntaxError):
            pass
        e = PixSyntaxError("bad")
        e.lineno, e.offset = 4, 7
        info = srv.error_info(e, "a\nb\nc\nd\n", "syntax")
        assert (info["line"], info["col"]) == (4, 7)

        class PixRuntimeError(RuntimeError):
            pass
        e2 = PixRuntimeError("boom")
        e2.line, e2.col, e2.file = 2, 3, "x.pxl"
        info = srv.error_info(e2, "a\nb\n", "runtime")
        assert (info["line"], info["col"], info["file"]) == (2, 3, "x.pxl")

    def test_regex_fallback(self):
        info = srv.error_info(RuntimeError("[X] failed (line 5)"), "\n" * 6, "runtime")
        assert info["line"] == 5
