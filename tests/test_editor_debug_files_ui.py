"""Stepping into an imported FUNC in the browser: the file opens read-only, the
call stack names file:line, breakpoints live per file.

Needs Playwright and a Chromium build; skipped when either is missing.
"""
from __future__ import annotations

import json

import pytest
from conftest import open_editor

LIB = """\
SET lib_k 3
EXPORT FUNC SMOOTH(k)
    SET twice $k * 2
    BLUR $twice
ENDFUNC
EXPORT FUNC level(v)
    SET r $v + 1
    RETURN $r
ENDFUNC
"""

MAIN = """\
FROM "lib/filters.pxl" IMPORT SMOOTH, level
ALLOC img 8 8 1 u8 9
USE img
SET a level(1)
SMOOTH 2
SET done 1
"""

BAD_LIB = 'EXPORT FUNC BAD()\n    SET fine 1\n    LOAD "missing.png"\nENDFUNC\n'
BAD_MAIN = 'FROM "lib/bad.pxl" IMPORT BAD\nSET a 1\nBAD\n'

PHONE = (390, 844)
STORE_KEY = "pixlang.breakpoints"


@pytest.fixture
def editor_url(tmp_path, serve_editor):
    (tmp_path / "lib").mkdir()
    (tmp_path / "lib" / "filters.pxl").write_text(LIB)
    (tmp_path / "lib" / "bad.pxl").write_text(BAD_LIB)
    return serve_editor({"main.pxl": MAIN, "bad_main.pxl": BAD_MAIN})


@pytest.fixture
def page(chromium, editor_url):
    page = open_editor(chromium, editor_url, "main.pxl")
    yield page
    page.close()


def status(page):
    return page.inner_text("#dbg-status-title")


def wait_status(page, text):
    page.wait_for_function(
        "t => document.querySelector('#dbg-status-title').textContent === t", arg=text)


def wait_in_file(page, place, band):
    """Paused in an imported file: status, the file shown and its current line marked."""
    wait_status(page, f"Paused at {place}")
    page.locator("#dbg-fileview:not([hidden]) .cm-debug-line", has_text=band).wait_for()


def wait_app_state(page, state):
    page.wait_for_function("s => document.querySelector('#app').dataset.debug === s", arg=state)


def press(page, button):
    page.click(f"#dbg-{button}")


def to_call_of_level(page):
    page.click("#btn-debug")
    wait_status(page, "Paused at line 2")
    for line in (3, 4):
        press(page, "step-over")
        wait_status(page, f"Paused at line {line}")


def stack_rows(page):
    return [row.strip() for row in page.locator(".dbg-frame").all_inner_texts()]


def stored_breakpoints(page):
    raw = page.evaluate(f"localStorage.getItem('{STORE_KEY}')")
    return json.loads(raw) if raw else {}


def test_step_into_opens_the_imported_file_at_the_called_line(page):
    to_call_of_level(page)
    press(page, "step-into")
    wait_in_file(page, "filters.pxl:7", "SET r $v + 1")
    assert page.is_visible("#dbg-fileview")
    assert page.inner_text("#dbg-fileview-path") == "lib/filters.pxl"
    assert "EXPORT FUNC level(v)" in page.inner_text("#dbg-file-host .cm-content")
    assert page.inner_text("#dbg-file-host .cm-debug-line").strip() == "SET r $v + 1"
    assert not page.is_visible("#codemirror-host")
    assert page.script_errors == []


def test_call_stack_and_variables_follow_the_callee(page):
    to_call_of_level(page)
    press(page, "step-into")
    wait_in_file(page, "filters.pxl:7", "SET r $v + 1")
    rows = stack_rows(page)
    assert "level(v=1)" in rows[0] and "filters.pxl:7" in rows[0]
    assert "main" in rows[1] and "L4" in rows[1]
    names = page.locator("#dbg-vars .dbg-var-name").all_inner_texts()
    assert "v" in names and "lib_k" in names
    press(page, "step-over")
    wait_in_file(page, "filters.pxl:8", "RETURN $r")
    shown = {row.locator(".dbg-var-name").inner_text(): row.locator(".dbg-var-val").inner_text()
             for row in page.locator("#dbg-vars .dbg-var").all()}
    assert shown["r"] == "2" and shown["v"] == "1"


def test_step_out_returns_to_the_edited_file(page):
    to_call_of_level(page)
    press(page, "step-into")
    wait_in_file(page, "filters.pxl:7", "SET r $v + 1")
    press(page, "step-out")
    wait_status(page, "Paused at line 5")
    assert not page.is_visible("#dbg-fileview")
    assert page.is_visible("#codemirror-host")
    assert page.inner_text("#codemirror-host .cm-debug-line").strip() == "SMOOTH 2"


def test_step_over_a_call_stays_in_the_edited_file(page):
    to_call_of_level(page)
    press(page, "step-over")
    wait_status(page, "Paused at line 5")
    assert not page.is_visible("#dbg-fileview")


def test_clicking_the_caller_frame_goes_back_to_the_call_site(page):
    to_call_of_level(page)
    press(page, "step-into")
    wait_in_file(page, "filters.pxl:7", "SET r $v + 1")
    page.locator(".dbg-frame").nth(1).click()
    assert not page.is_visible("#dbg-fileview")
    assert page.inner_text("#codemirror-host .cm-debug-site").strip() == "SET a level(1)"
    page.locator(".dbg-frame").nth(0).click()
    assert page.is_visible("#dbg-fileview")


def test_the_back_button_shows_the_edited_file(page):
    to_call_of_level(page)
    press(page, "step-into")
    wait_in_file(page, "filters.pxl:7", "SET r $v + 1")
    assert page.inner_text("#dbg-fileview-back-name") == "main.pxl"
    page.click("#dbg-fileview-back")
    assert not page.is_visible("#dbg-fileview")
    assert page.is_visible("#codemirror-host")


def test_the_imported_file_cannot_be_edited(page):
    to_call_of_level(page)
    press(page, "step-into")
    wait_in_file(page, "filters.pxl:7", "SET r $v + 1")
    page.click("#dbg-file-host .cm-content")
    page.keyboard.type("SET x 1")
    assert "SET x 1" not in page.inner_text("#dbg-file-host .cm-content")


def test_breakpoint_set_in_the_imported_file_survives_a_restart(page):
    to_call_of_level(page)
    press(page, "step-into")
    wait_in_file(page, "filters.pxl:7", "SET r $v + 1")
    line = page.locator("#dbg-file-host .cm-line").nth(7)          # RETURN $r
    box = line.bounding_box()
    gutter = page.locator("#dbg-file-host .cm-debug-gutter").bounding_box()
    page.mouse.click(gutter["x"] + gutter["width"] / 2, box["y"] + box["height"] / 2)
    page.wait_for_function("k => localStorage.getItem(k) !== null", arg=STORE_KEY)
    assert stored_breakpoints(page)["ws:lib/filters.pxl"] == [{"line": 8, "condition": None}]
    assert "filters.pxl:8" in page.inner_text("#dbg-bps")
    press(page, "stop")
    wait_app_state(page, "stopped")
    page.click("#btn-debug")
    wait_in_file(page, "filters.pxl:8", "RETURN $r")
    press(page, "continue")
    wait_app_state(page, "finished")
    assert not page.is_visible("#dbg-fileview")


def test_an_error_inside_the_imported_func_is_shown_where_it_happened(chromium, editor_url):
    page = open_editor(chromium, editor_url, "bad_main.pxl")
    page.click("#btn-debug")
    wait_status(page, "Paused at line 2")
    press(page, "continue")
    wait_status(page, "Failed at bad.pxl:3")
    page.wait_for_selector("#dbg-fileview", state="visible")
    assert page.inner_text("#dbg-fileview-path") == "lib/bad.pxl"
    assert "LOAD" in page.inner_text("#dbg-file-host .cm-debug-line")
    page.click("#dbg-fileview-back")
    assert page.is_visible("#codemirror-host")
    page.close()


@pytest.mark.parametrize("theme", ["dark", "light"])
def test_phone_width_keeps_the_file_bar_and_the_page_width(chromium, editor_url, theme):
    page = open_editor(chromium, editor_url, "main.pxl", theme=theme, viewport=PHONE)
    page.keyboard.press("Control+Shift+D")
    wait_status(page, "Paused at line 2")
    for line in (3, 4):
        page.keyboard.press("F10")
        wait_status(page, f"Paused at line {line}")
    page.keyboard.press("F11")
    wait_in_file(page, "filters.pxl:7", "SET r $v + 1")
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    bar = page.locator(".dbg-fileview-bar").bounding_box()
    back = page.locator("#dbg-fileview-back").bounding_box()
    assert bar["width"] <= PHONE[0] and back["x"] + back["width"] <= PHONE[0]
    assert page.locator("#dbg-file-host .cm-debug-line").is_visible()
    assert page.script_errors == []
    page.close()
