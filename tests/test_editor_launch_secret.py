"""The editor page, and the API token inside it, go only to whoever holds the launch secret.

Any local user can connect to 127.0.0.1; without the secret printed by `pixlang editor` they
get no token and so cannot write files or run pipelines as the editor's user.
"""
from __future__ import annotations

import logging
import re
import threading
from urllib.request import Request, urlopen

import pytest

pytest.importorskip("flask")

from pixlang import cli
from pixlang.editor.server import create_app, launch_url

TOKEN = "api-token-for-launch-tests"
SECRET = "launch-secret-for-tests_0123456789"


@pytest.fixture
def app(tmp_path):
    a = create_app(tmp_path, token=TOKEN, launch_secret=SECRET)
    a.config["TESTING"] = True
    return a


@pytest.fixture
def client(app):
    with app.test_client() as c:
        yield c


def launch(client, secret=SECRET, **headers):
    return client.post("/launch", json={"secret": secret}, headers=headers)


class TestPageNeedsTheSecret:
    def test_no_cookie_is_forbidden_and_explains_itself(self, client):
        r = client.get("/")
        assert r.status_code == 403
        text = r.get_data(as_text=True)
        assert "pixlang editor" in text and "#launch=" in text
        assert TOKEN not in text and SECRET not in text

    def test_wrong_secret_is_forbidden_and_sets_no_cookie(self, client):
        r = launch(client, "guess")
        assert r.status_code == 403
        assert "Set-Cookie" not in r.headers
        assert client.get("/").status_code == 403

    def test_a_malformed_body_is_forbidden(self, client):
        assert client.post("/launch", json={"secret": ["x"]}).status_code == 403
        assert client.post("/launch", json={}).status_code == 403
        assert client.post("/launch", data="secret=" + SECRET,
                           content_type="text/plain").status_code == 415

    def test_the_right_secret_sets_a_strict_http_only_cookie(self, client):
        r = launch(client)
        assert r.status_code == 204
        cookie = r.headers["Set-Cookie"]
        assert "HttpOnly" in cookie and "SameSite=Strict" in cookie and "Path=/" in cookie
        assert "Secure" not in cookie
        assert SECRET not in cookie

    def test_the_cookie_opens_the_page_with_the_token(self, client):
        launch(client)
        r = client.get("/")
        assert r.status_code == 200
        assert f'content="{TOKEN}"'.encode() in r.data
        assert SECRET.encode() not in r.data

    def test_the_cookie_is_not_the_secret(self, client):
        launch(client)
        assert SECRET not in [c.value for c in client._cookies.values()]

    def test_a_forged_cookie_is_not_enough(self, client):
        launch(client)
        name = next(iter(client._cookies.values())).key
        client.delete_cookie(name)
        client.set_cookie(name, "made-up")
        assert client.get("/").status_code == 403

    def test_the_secret_in_the_query_string_is_ignored(self, client):
        assert client.get(f"/?launch={SECRET}").status_code == 403

    def test_editors_on_different_ports_do_not_share_a_cookie_name(self, tmp_path):
        names = []
        for secret in (SECRET, "another-secret-entirely"):
            with create_app(tmp_path, token=TOKEN, launch_secret=secret).test_client() as c:
                c.post("/launch", json={"secret": secret})
                names.append(next(iter(c._cookies.values())).key)
        assert names[0] != names[1]


class TestEverythingElseStaysGuarded:
    def test_api_still_needs_the_token(self, client):
        launch(client)
        assert client.get("/api/files").status_code == 403

    def test_cookie_and_token_open_the_api(self, client):
        launch(client)
        assert client.get("/api/files", headers={"X-PixLang-Token": TOKEN}).status_code == 200

    def test_foreign_host_and_origin_are_still_refused(self, client):
        assert launch(client, Host="attacker.example:7478").status_code == 403
        assert launch(client, Origin="http://evil.example").status_code == 403
        launch(client)
        assert client.get("/", headers={"Host": "attacker.example"}).status_code == 403

    def test_a_cross_site_launch_is_refused(self, client):
        assert launch(client, **{"Sec-Fetch-Site": "cross-site"}).status_code == 403

    def test_the_gate_can_be_switched_off_for_an_embedder(self, tmp_path):
        open_app = create_app(tmp_path, token=TOKEN, require_launch_secret=False)
        with open_app.test_client() as c:
            assert c.get("/").status_code == 200
            assert c.post("/launch", json={"secret": "x"}).status_code == 404

    def test_the_default_is_to_require_it(self, tmp_path):
        with create_app(tmp_path, token=TOKEN).test_client() as c:
            assert c.get("/").status_code == 403

    def test_a_generated_secret_is_long_and_differs_per_app(self, tmp_path):
        a, b = create_app(tmp_path), create_app(tmp_path)
        secrets_ = a.config["PIXLANG_LAUNCH_SECRET"], b.config["PIXLANG_LAUNCH_SECRET"]
        assert secrets_[0] != secrets_[1] and all(len(s) >= 32 for s in secrets_)


class TestTheSecretStaysOffTheWire:
    def test_no_log_line_response_or_redirect_carries_it(self, tmp_path, caplog):
        from werkzeug.serving import make_server
        app = create_app(tmp_path, token=TOKEN, launch_secret=SECRET)
        server = make_server("127.0.0.1", 0, app, threaded=True)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{server.server_port}"
        seen = []
        try:
            with caplog.at_level(logging.DEBUG):
                with pytest.raises(OSError):
                    urlopen(base + "/")
                request = Request(base + "/launch", method="POST", data=b'{"secret": "%s"}' % SECRET.encode(),
                                  headers={"Content-Type": "application/json"})
                with urlopen(request) as response:
                    seen.append(str(response.headers))
                    cookie = response.headers["Set-Cookie"].split(";")[0]
                with urlopen(Request(base + "/", headers={"Cookie": cookie})) as response:
                    seen.append(str(response.headers) + response.read().decode("utf-8"))
        finally:
            server.shutdown()
        assert SECRET not in "\n".join(seen)
        assert SECRET not in caplog.text


class TestCommandLine:
    def test_the_printed_url_carries_the_secret_in_the_fragment(self, tmp_path, monkeypatch, capsys):
        from flask import Flask
        ran = []
        monkeypatch.setattr(Flask, "run", lambda self, **kw: ran.append(self))
        cli.main(["editor", "--no-browser", "--workspace", str(tmp_path), "--port", "7999"])
        out = capsys.readouterr().out
        secret = ran[0].config["PIXLANG_LAUNCH_SECRET"]
        assert f"http://localhost:7999/#launch={secret}" in out
        assert re.search(r"#launch=[A-Za-z0-9_-]{32,}", out)

    def test_the_browser_gets_the_same_address(self, tmp_path, monkeypatch):
        import webbrowser

        from flask import Flask
        opened = threading.Event()
        secrets_, urls = [], []
        monkeypatch.setattr(Flask, "run", lambda self, **kw: secrets_.append(self.config["PIXLANG_LAUNCH_SECRET"]))
        monkeypatch.setattr(webbrowser, "open", lambda url: (urls.append(url), opened.set()))
        monkeypatch.setattr("time.sleep", lambda s: None)
        cli.main(["editor", "--workspace", str(tmp_path), "--port", "7999"])
        assert opened.wait(5)
        assert urls == [launch_url(7999, secrets_[0])]

    def test_launch_url(self):
        assert launch_url(7478, "abc") == "http://localhost:7478/#launch=abc"
