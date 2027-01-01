"""Fixtures for tests that drive the editor in a real browser."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest
from helpers import launch_url_for

TOKEN = "browser-test-token"
PAGE_TIMEOUT_MS = 5000
LOCKED_PAGE_LOG = "Failed to load resource: the server responded with a status of 403 (FORBIDDEN)"


def browser_required() -> bool:
    """CI must exercise the editor in a browser; a silent skip there hid a whole test tier."""
    explicit = os.environ.get("PIXLANG_REQUIRE_BROWSER")
    if explicit is not None:
        return explicit.strip().lower() not in ("", "0", "false", "no")
    return bool(os.environ.get("CI"))


def playwright_api():
    if browser_required():
        from playwright import sync_api
        return sync_api
    return pytest.importorskip("playwright.sync_api")


def launch_chromium(pw, sync_api):
    try:
        return pw.chromium.launch(executable_path=os.environ.get("PIXLANG_TEST_CHROMIUM") or None)
    except sync_api.Error as exc:
        message = f"Chromium is not available: {str(exc).splitlines()[0]}"
        if browser_required():
            pytest.fail(message, pytrace=False)
        pytest.skip(message)


@pytest.fixture(scope="module")
def chromium():
    sync_api = playwright_api()
    with sync_api.sync_playwright() as pw:
        browser = launch_chromium(pw, sync_api)
        yield browser
        browser.close()


@pytest.fixture
def serve_editor(tmp_path):
    """Start an editor on tmp_path; the factory writes the given files and returns its URL."""
    pytest.importorskip("flask")
    from werkzeug.serving import make_server

    from pixlang.editor.server import create_app

    servers = []

    def start(files):
        for name, content in files.items():
            (tmp_path / name).write_text(content)
        app = create_app(tmp_path, token=TOKEN)
        server = make_server("127.0.0.1", 0, app, threaded=True)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return launch_url_for(server, app)

    yield start
    for server in servers:
        server.shutdown()


def open_editor(browser, url, name, *, theme="dark", viewport=(1280, 800)):
    """Open workspace file *name*; script errors collect in ``page.script_errors``."""
    page = browser.new_page(viewport={"width": viewport[0], "height": viewport[1]})
    page.set_default_timeout(PAGE_TIMEOUT_MS)
    page.script_errors = []
    page.on("pageerror", lambda exc: page.script_errors.append(str(exc)))
    page.on("console", lambda msg: page.script_errors.append(msg.text) if msg.type == "error" else None)
    session = {"file": {"kind": "workspace", "path": name, "name": name}}
    page.add_init_script(
        f"localStorage.setItem('pixlang.session', {json.dumps(json.dumps(session))});"
        f"localStorage.setItem('pixlang.theme', {json.dumps(theme)});")
    page.goto(url)
    page.wait_for_selector(".cm-content", timeout=15000)
    # the launch address first meets the locked page; Chromium logs its 403 as a console error
    if LOCKED_PAGE_LOG in page.script_errors:
        page.script_errors.remove(LOCKED_PAGE_LOG)
    return page


DEFAULT_RECURSION_LIMIT = sys.getrecursionlimit()


@pytest.fixture(autouse=True)
def _restore_recursion_limit():
    """Executors raise the limit while they run; two overlapping runs (a paused debug
    session and the next test) can restore each other's value and leave it raised,
    which makes the deep-nesting tests order dependent."""
    sys.setrecursionlimit(DEFAULT_RECURSION_LIMIT)
    yield
    sys.setrecursionlimit(DEFAULT_RECURSION_LIMIT)


REPO_ROOT = Path(__file__).resolve().parent.parent


def _untracked_files() -> set[str]:
    try:
        out = subprocess.run(["git", "ls-files", "--others", "--exclude-standard"],
                             cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return set()                    # an sdist or a checkout without git has nothing to guard
    return set(out.splitlines())


@pytest.fixture(scope="session", autouse=True)
def _no_stray_files_in_the_repository():
    """A test that writes to a relative path pollutes the checkout (and once got committed)."""
    before = _untracked_files()
    yield
    stray = sorted(_untracked_files() - before)
    assert not stray, f"the test run left untracked files in the repository: {stray}"
