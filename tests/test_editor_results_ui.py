"""The Results tab shows verdict, measurements and checks after a run.

Needs Playwright and a Chromium build; skipped when either is missing.
"""
from __future__ import annotations

import json
import os
import threading

import cv2
import numpy as np
import pytest

pytest.importorskip("flask")
sync_api = pytest.importorskip("playwright.sync_api")

from werkzeug.serving import make_server  # noqa: E402

from pixlang.editor.server import create_app  # noqa: E402

REJECTED = ('LOAD "in.png"\nMEASURE w width px\nCHECK $w == 30 "width $w"\n'
            'CHECK 5 <= $w <= 25 "width $w:.1f out of range"\n')
ACCEPTED = 'LOAD "in.png"\nMEASURE w width px\nCHECK $w == 30\n'
BROKEN = 'LOAD "in.png"\nMEASURE w width px\nSET x ($missing + 1)\n'


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as pw:
        try:
            b = pw.chromium.launch(executable_path=os.environ.get("PIXLANG_TEST_CHROMIUM"))
        except sync_api.Error as exc:
            pytest.skip(f"Chromium is not available: {str(exc).splitlines()[0]}")
        yield b
        b.close()


@pytest.fixture
def workspace(tmp_path):
    cv2.imwrite(str(tmp_path / "in.png"), np.full((20, 30, 3), 90, np.uint8))
    for name, source in (("rejected", REJECTED), ("accepted", ACCEPTED), ("broken", BROKEN)):
        (tmp_path / f"{name}.pxl").write_text(source)
    return tmp_path


@pytest.fixture
def base_url(workspace):
    app = create_app(workspace, token="results-ui-token")
    server = make_server("127.0.0.1", 0, app, threaded=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def open_file(browser, base_url, name, theme="dark"):
    page = browser.new_page(viewport={"width": 1280, "height": 800})
    page.script_errors = []
    page.on("pageerror", lambda exc: page.script_errors.append(str(exc)))
    session = {"file": {"kind": "workspace", "path": f"{name}.pxl", "name": f"{name}.pxl"}}
    page.add_init_script(
        f"localStorage.setItem('pixlang.session', {json.dumps(json.dumps(session))});"
        f"localStorage.setItem('pixlang.theme', {json.dumps(theme)});")
    page.goto(base_url)
    page.wait_for_selector("#badge-results:not([hidden])", timeout=15000)
    page.click("#tab-results")
    return page


def test_rejected_part_lists_measurements_and_failed_checks(browser, base_url):
    page = open_file(browser, base_url, "rejected")
    assert page.inner_text("#badge-results") == "FAIL"
    assert page.get_attribute("#tab-results", "aria-selected") == "true"
    assert "FAIL" in page.inner_text(".results-head")
    assert page.get_by_role("table").count() == 1
    row = page.locator(".res-table tbody tr").first
    assert [c.strip() for c in row.locator("th,td").all_inner_texts()] == ["w", "30", "px", "Ln 2"]
    checks = page.locator(".check")
    assert checks.count() == 2
    assert "passed" in checks.nth(0).get_attribute("class")
    failed = checks.nth(1)
    assert "failed" in failed.get_attribute("class")
    assert "width 30.0 out of range" in failed.inner_text()
    assert "values 5, 30, 25" in failed.inner_text()
    assert page.script_errors == []
    page.close()


def test_clicking_a_check_jumps_to_its_line(browser, base_url):
    page = open_file(browser, base_url, "rejected")
    page.locator(".check.failed button").click()
    assert "CHECK 5 <= $w <= 25" in page.inner_text(".cm-activeLine")
    page.close()


def test_accepted_part_shows_a_pass_badge(browser, base_url):
    page = open_file(browser, base_url, "accepted", theme="light")
    assert page.inner_text("#badge-results") == "PASS"
    assert page.locator(".check.failed").count() == 0
    page.close()


def test_broken_pipeline_shows_error_and_the_reason(browser, base_url):
    page = open_file(browser, base_url, "broken")
    assert page.inner_text("#badge-results") == "ERROR"
    assert "Undefined variable" in page.inner_text(".results-why")
    assert page.locator(".res-table tbody tr").count() == 1
    page.close()


def test_output_tab_does_not_say_finished_for_a_rejected_part(browser, base_url):
    page = open_file(browser, base_url, "rejected")
    page.evaluate("document.querySelector('#tab-output').click()")
    text = page.inner_text("#output-pre")
    assert "verdict FAIL" in text
    assert "\u2713 Finished" not in text
    assert page.locator("#output-pre .o-err").count() >= 1
    page.close()


def test_output_tab_says_finished_for_an_accepted_part(browser, base_url):
    page = open_file(browser, base_url, "accepted")
    page.evaluate("document.querySelector('#tab-output').click()")
    assert "\u2713 Finished" in page.inner_text("#output-pre")
    page.close()
