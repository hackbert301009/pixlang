"""The Timing tab shows the image size and memory peak per line when the Memory switch was on for the run."""
from __future__ import annotations

import json

import pytest
from conftest import open_editor

SOURCE = 'ALLOC img 40 30 1 u8 90\nUSE img\nBLUR 3\nREPEAT 2\nBLUR 5\nEND\n'


@pytest.fixture
def page(chromium, serve_editor):
    page = open_editor(chromium, serve_editor({"part.pxl": SOURCE}), "part.pxl")
    page.run_bodies = []
    page.on("request", lambda req: page.run_bodies.append(json.loads(req.post_data))
            if req.url.endswith("/api/run") else None)
    yield page
    page.close()


def run(page):
    page.click("#btn-run")
    page.wait_for_selector("#bp-timing .trow", state="attached")


def test_the_switch_is_only_offered_on_the_timing_tab(page):
    assert not page.locator("#btn-profile").is_visible()
    page.click("#tab-timing")
    assert page.locator("#btn-profile").is_visible()
    assert page.get_by_role("switch", name="Measure memory").get_attribute("aria-checked") == "false"
    page.click("#tab-problems")
    assert not page.locator("#btn-profile").is_visible()


def test_without_the_switch_the_run_asks_for_nothing_and_the_rows_are_unchanged(page):
    run(page)
    assert "profile" not in page.run_bodies[-1]
    assert page.locator("#bp-timing .tm").count() == 0
    assert page.locator("#bp-timing .trow").count() == 2


def test_with_the_switch_rows_gain_image_size_and_peak_columns(page):
    page.click("#tab-timing")
    page.click("#btn-profile")
    assert page.get_attribute("#btn-profile", "aria-checked") == "true"
    run(page)
    assert page.run_bodies[-1]["profile"] is True
    page.click("#tab-timing")
    page.wait_for_selector("#bp-timing .with-memory")
    rows = page.locator("#bp-timing button.trow")
    assert rows.count() == 2
    assert rows.nth(0).locator(".tm").first.inner_text() == "1.2 KB"
    assert rows.nth(0).locator(".tm").first.get_attribute("title") == "30×40 uint8"
    assert page.locator("#bp-timing .trow-head").inner_text().split() == ["time", "image", "peak"]
    assert page.script_errors == []


def test_switching_on_after_a_run_says_to_run_again_and_the_choice_is_kept(page):
    run(page)
    page.click("#tab-timing")
    page.click("#btn-profile")
    assert "Run again to measure memory." in page.inner_text("#bp-timing")
    page.reload()
    page.wait_for_selector(".cm-content")
    page.click("#tab-timing")
    assert page.get_attribute("#btn-profile", "aria-checked") == "true"
