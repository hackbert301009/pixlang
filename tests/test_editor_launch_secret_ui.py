"""In a real browser: the launch address unlocks the editor once and leaves no trace of the secret."""
from __future__ import annotations

import threading

import pytest
from helpers import launch_url_for

pytest.importorskip("flask")

from werkzeug.serving import make_server  # noqa: E402

from pixlang.editor.server import create_app  # noqa: E402


@pytest.fixture
def served(tmp_path):
    app = create_app(tmp_path, token="ui-launch-token")
    server = make_server("127.0.0.1", 0, app, threaded=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield app, server
    server.shutdown()


def watch(page):
    sent = []
    page.on("request", lambda r: sent.append((r.url, r.headers.get("referer", ""))))
    return sent


def test_the_launch_address_opens_the_editor_and_drops_the_secret(chromium, served):
    app, server = served
    secret = app.config["PIXLANG_LAUNCH_SECRET"]
    page = chromium.new_page()
    sent = watch(page)
    page.goto(launch_url_for(server, app))
    page.wait_for_selector(".cm-content", timeout=15000)
    assert secret not in page.url
    assert secret not in page.evaluate("document.referrer")
    assert all(secret not in url and secret not in referer for url, referer in sent)
    assert "pixlang_session_" not in page.evaluate("document.cookie")
    page.close()


def test_the_bare_address_shows_the_explanation(chromium, served):
    app, server = served
    page = chromium.new_page()
    page.goto(f"http://127.0.0.1:{server.server_port}/")
    assert "locked" in page.inner_text("h1")
    assert page.locator(".cm-content").count() == 0
    page.close()


def test_a_wrong_code_says_so(chromium, served):
    app, server = served
    page = chromium.new_page()
    page.goto(f"http://127.0.0.1:{server.server_port}/#launch=wrong")
    page.wait_for_function("document.getElementById('launch-status').textContent.includes('not the one')")
    assert page.locator(".cm-content").count() == 0
    assert "wrong" not in page.url
    page.close()
