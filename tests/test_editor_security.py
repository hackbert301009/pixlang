"""Editor security hardening and the run timeout."""
from __future__ import annotations

import time
from pathlib import Path

import pytest

pytest.importorskip("flask")
from helpers import pxl_path

from pixlang.editor.server import create_app  # noqa: E402

TOKEN = "test-token-123"


@pytest.fixture
def ws(tmp_path):
    root = tmp_path / "ws"
    root.mkdir()
    return root


@pytest.fixture
def app(ws):
    a = create_app(ws, token=TOKEN, run_timeout=5.0, require_launch_secret=False)
    a.config["TESTING"] = True
    return a


@pytest.fixture
def client(app):
    with app.test_client() as c:
        c.environ_base["HTTP_X_PIXLANG_TOKEN"] = TOKEN
        yield c


@pytest.fixture
def raw(app):
    """Client without the token header."""
    with app.test_client() as c:
        yield c


class TestSecurity:
    def test_index_injects_token(self, raw):
        r = raw.get("/")
        assert r.status_code == 200
        assert TOKEN.encode() in r.data
        assert b"{{PIXLANG_TOKEN}}" not in r.data

    def test_missing_token_rejected(self, raw):
        r = raw.post("/api/run", json={"code": ""})
        assert r.status_code == 403

    def test_wrong_token_rejected(self, raw):
        r = raw.post("/api/run", json={"code": ""}, headers={"X-PixLang-Token": "nope"})
        assert r.status_code == 403

    def test_get_api_requires_token(self, raw):
        assert raw.get("/api/files").status_code == 403

    def test_text_plain_rejected(self, client):
        r = client.post("/api/run", data='{"code": ""}', content_type="text/plain")
        assert r.status_code == 415

    def test_form_post_rejected(self, client):
        r = client.post("/api/files/save", data={"path": "x.pxl", "code": "X"})
        assert r.status_code == 415

    def test_bad_origin_rejected(self, client):
        r = client.post("/api/run", json={"code": ""},
                        headers={"Origin": "http://evil.example"})
        assert r.status_code == 403

    def test_null_origin_rejected(self, client):
        r = client.post("/api/run", json={"code": ""}, headers={"Origin": "null"})
        assert r.status_code == 403

    def test_local_origin_allowed(self, client):
        r = client.post("/api/run", json={"code": ""},
                        headers={"Origin": "http://127.0.0.1:7478"})
        assert r.status_code == 200

    def test_cross_site_fetch_rejected(self, client):
        r = client.post("/api/run", json={"code": ""},
                        headers={"Sec-Fetch-Site": "cross-site"})
        assert r.status_code == 403

    def test_dns_rebinding_host_rejected(self, client):
        r = client.get("/", headers={"Host": "attacker.example:7478"})
        assert r.status_code == 403
        r = client.post("/api/run", json={"code": ""}, headers={"Host": "evil.test"})
        assert r.status_code == 403

    def test_path_escape_rejected(self, client, ws):
        for bad in ("../outside.pxl", "/etc/passwd", "sub/../../x.pxl", "a.txt"):
            r = client.post("/api/files/save", json={"path": bad, "code": "X"})
            assert r.status_code == 400, bad
            r = client.post("/api/files/read", json={"path": bad})
            assert r.status_code == 404, bad
        assert not (ws.parent / "outside.pxl").exists()

    @pytest.mark.parametrize("bad", [
        "..\\outside.pxl", "sub\\..\\..\\outside.pxl", "C:\\Windows\\x.pxl", "C:/Windows/x.pxl",
        "C:x.pxl", "\\\\server\\share\\x.pxl", "//server/share/x.pxl", "\\\\?\\C:\\x.pxl",
    ])
    def test_windows_style_path_escapes_rejected(self, client, ws, bad):
        assert client.post("/api/files/save", json={"path": bad, "code": "X"}).status_code == 400
        assert client.post("/api/files/read", json={"path": bad}).status_code == 404
        assert not (ws.parent / "outside.pxl").exists()

    @pytest.mark.parametrize("bad", ["con.pxl", "sub/NUL.pxl", "x.pxl:stream.pxl", "sub /x.pxl", "sub./x.pxl"])
    def test_windows_devices_and_streams_are_no_workspace_files(self, client, ws, monkeypatch, bad):
        from pixlang.commands import confine
        monkeypatch.setattr(confine, "_on_windows", lambda: True)
        assert client.post("/api/files/save", json={"path": bad, "code": "X"}).status_code == 400
        assert client.post("/api/files/read", json={"path": bad}).status_code == 404

    def test_include_outside_workspace_does_not_leak(self, client, tmp_path):
        secret = tmp_path / "secret.pxl"
        secret.write_text("TOPSECRET_VALUE here\n")
        r = client.post("/api/run", json={"code": f'INCLUDE "{pxl_path(secret)}"\n'})
        d = r.get_json()
        assert d["error"]
        assert "TOPSECRET" not in r.get_data(as_text=True)
        r = client.post("/api/run", json={"code": 'INCLUDE "/etc/hostname"\n'})
        assert "outside" in r.get_json()["error"] or "pxl" in r.get_json()["error"]

    def test_oversized_body_rejected(self, client):
        r = client.post("/api/lint", json={"code": "#" * (3 * 1024 * 1024)})
        assert r.status_code == 413

    def test_security_headers(self, client):
        r = client.get("/")
        assert "frame-ancestors 'none'" in r.headers["Content-Security-Policy"]
        assert r.headers["X-Content-Type-Options"] == "nosniff"


class TestTimeout:
    def test_run_timeout_reported(self, ws, monkeypatch):
        from pixlang.commands import registry as base
        from pixlang.commands.registry import CommandRegistry
        reg = CommandRegistry()
        reg._commands = dict(base._commands)

        @reg.register("SLOW_TEST")
        def _slow(image):
            time.sleep(0.3)
            return image

        a = create_app(ws, token=TOKEN, run_timeout=0.5, registry=reg, plugins=False)
        with a.test_client() as c:
            c.environ_base["HTTP_X_PIXLANG_TOKEN"] = TOKEN
            code = "REPEAT 50\nSLOW_TEST\nEND\n"
            t0 = time.time()
            d = c.post("/api/run", json={"code": code}).get_json()
            assert time.time() - t0 < 3
            assert d["error_info"]["kind"] == "timeout"
            assert d["ok"] is False
            # the worker stops cooperatively, so the next run works
            time.sleep(0.5)
            d2 = c.post("/api/run", json={"code": ""}).get_json()
            assert d2["error"] is None


class TestFileSizeCap:
    def test_a_huge_pipeline_file_is_refused_before_it_is_read(self, client, ws, monkeypatch):
        from pixlang.linker import MAX_LINKED_FILE_BYTES
        (ws / "big.pxl").write_bytes(b"#" * (MAX_LINKED_FILE_BYTES + 1))
        reads = []
        real = Path.read_text
        monkeypatch.setattr(Path, "read_text", lambda self, *a, **k: reads.append(self) or real(self, *a, **k))
        r = client.post("/api/files/read", json={"path": "big.pxl"})
        assert r.status_code == 413
        assert "MiB" in r.get_json()["error"] and "big.pxl" in r.get_json()["error"]
        assert "#" * 100 not in r.get_data(as_text=True)
        assert reads == []

    def test_a_file_at_the_limit_is_served(self, client, ws):
        from pixlang.linker import MAX_LINKED_FILE_BYTES
        (ws / "edge.pxl").write_bytes(b"#" * MAX_LINKED_FILE_BYTES)
        r = client.post("/api/files/read", json={"path": "edge.pxl"})
        assert r.status_code == 200 and len(r.get_json()["code"]) == MAX_LINKED_FILE_BYTES

    def test_examples_are_capped_too(self, ws, tmp_path):
        from pixlang.linker import MAX_LINKED_FILE_BYTES
        examples = tmp_path / "examples"
        examples.mkdir()
        (examples / "small.pxl").write_text("# small one\nLOAD \"a.png\"\n", encoding="utf-8")
        (examples / "huge.pxl").write_bytes(b"# x\n" + b"#" * (MAX_LINKED_FILE_BYTES + 1))
        app = create_app(ws, token=TOKEN, examples_dir=examples, require_launch_secret=False)
        with app.test_client() as c:
            c.environ_base["HTTP_X_PIXLANG_TOKEN"] = TOKEN
            assert c.get("/api/examples/huge").status_code == 413
            assert c.get("/api/examples/small").status_code == 200
            listed = {e["name"]: e["description"] for e in c.get("/api/examples").get_json()["examples"]}
        assert listed == {"huge": "", "small": "small one"}
