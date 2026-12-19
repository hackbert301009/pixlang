"""ARIA structure of the editor's splitters and tab lists."""
from __future__ import annotations

import pytest
from conftest import open_editor

PHONE = (390, 844)

SOURCE = 'ALLOC img 30 20 1 u8 90\nUSE img\n'

SEPARATORS = """() => [...document.querySelectorAll('[role=separator]')].map(el => ({
  name: el.dataset.split,
  now: el.getAttribute('aria-valuenow'), min: el.getAttribute('aria-valuemin'),
  max: el.getAttribute('aria-valuemax')}))"""

TABLIST_STRANGERS = """() => [...document.querySelectorAll('[role=tablist]')].flatMap(list =>
  [...list.children].filter(el => el.getAttribute('role') !== 'tab')
    .map(el => (list.getAttribute('aria-label') || list.className) + ' > ' + el.tagName + '.' + el.className))"""


@pytest.fixture(params=["dark", "light"])
def page(request, chromium, serve_editor):
    page = open_editor(chromium, serve_editor({"part.pxl": SOURCE}), "part.pxl",
                       theme=request.param)
    yield page
    page.close()


def test_every_splitter_reports_its_position_and_range(page):
    separators = page.evaluate(SEPARATORS)
    assert {s["name"] for s in separators} == {"sidebar", "bottom", "right", "flow"}
    for s in separators:
        now, low, high = (float(s[k]) for k in ("now", "min", "max"))
        assert low <= now <= high, s


def test_a_splitter_key_press_updates_its_value(page):
    before = float(page.get_attribute("[data-split=sidebar]", "aria-valuenow"))
    page.focus("[data-split=sidebar]")
    page.keyboard.press("ArrowRight")
    assert float(page.get_attribute("[data-split=sidebar]", "aria-valuenow")) > before


def test_tab_lists_contain_only_tabs(page):
    assert page.evaluate(TABLIST_STRANGERS) == []


def test_flow_toggle_in_the_activity_bar_is_a_pressed_button(page):
    toggle = page.locator("#act-flow")
    assert toggle.get_attribute("role") in (None, "button")
    assert toggle.get_attribute("aria-pressed") in ("true", "false")
    state = toggle.get_attribute("aria-pressed")
    toggle.click()
    assert toggle.get_attribute("aria-pressed") != state


def test_page_has_exactly_one_h1(page):
    assert page.locator("h1").count() == 1
    assert page.inner_text("h1").strip()


@pytest.fixture
def phone(chromium, serve_editor):
    page = open_editor(chromium, serve_editor({"part.pxl": SOURCE}), "part.pxl", viewport=PHONE)
    yield page
    page.close()


def test_menu_button_has_an_accessible_name_on_a_phone(phone):
    assert phone.get_by_role("button", name="PixLang menu").count() == 1
