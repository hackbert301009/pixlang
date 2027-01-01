"""The editor must start however mangled its saved browser state is.

Needs Playwright and a Chromium build; skipped when either is missing (failed when CI is set).
"""
from __future__ import annotations

import json
import threading

import pytest
from conftest import launch_chromium, playwright_api

pytest.importorskip("flask")
sync_api = playwright_api()

from helpers import launch_url_for  # noqa: E402
from werkzeug.serving import make_server  # noqa: E402

from pixlang.editor.server import create_app  # noqa: E402

STORAGE_KEYS = ["autoRun", "flowScale", "session", "layout", "ui", "bottomTab", "previewMode",
                "dbgCollapsed", "breakpoints", "watch", "theme"]
GARBAGE = ["5", "-5", "{}", "[]", "null", '"text"', "true", '{"a":{"b":[1]}}',
           '{"file":{"kind":"workspace","path":5,"name":"x"},"draft":7}', "[1,{},null]"]


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as pw:
        b = launch_chromium(pw, sync_api)
        yield b
        b.close()


@pytest.fixture
def base_url(tmp_path):
    app = create_app(tmp_path, token="boot-token")
    server = make_server("127.0.0.1", 0, app, threaded=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield launch_url_for(server, app)
    server.shutdown()


@pytest.mark.parametrize("value", GARBAGE)
def test_boots_with_garbage_in_every_key(browser, base_url, value):
    page = browser.new_page()
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    seed = {f"pixlang.{k}": value for k in STORAGE_KEYS}
    page.add_init_script(
        f"for (const [k, v] of Object.entries({json.dumps(seed)})) localStorage.setItem(k, v);")
    page.goto(base_url)
    page.wait_for_selector(".cm-editor", timeout=15000)
    assert page.is_visible("#btn-run")
    assert errors == []
    page.close()
