"""ARIA structure of the editor's splitters and tab lists."""
from __future__ import annotations

import pytest
from conftest import open_editor

MIN_TEXT_CONTRAST = 4.5
PHONE = (390, 844)

SOURCE = 'ALLOC img 30 20 1 u8 90\nUSE img\n'

LUMINANCE_JS = """
const lum = ([r, g, b]) => [r, g, b].map(v => { v /= 255; return v <= .03928 ? v / 12.92 : ((v + .055) / 1.055) ** 2.4; })
  .reduce((acc, v, i) => acc + v * [.2126, .7152, .0722][i], 0);
const rgb = css => css.match(/[\\d.]+/g).map(Number);
"""

RUN_CONTRAST = """() => {""" + LUMINANCE_JS + """
  const over = (top, under) => {
    const alpha = top.length > 3 ? top[3] : 1;
    return top.slice(0, 3).map((v, i) => v * alpha + under[i] * (1 - alpha));
  };
  const button = document.querySelector('#btn-run');
  const base = rgb(getComputedStyle(button).backgroundColor);
  return [button.querySelector('span'), button.querySelector('kbd')].map(el => {
    const bg = over(rgb(getComputedStyle(el).backgroundColor), base);
    const fg = over(rgb(getComputedStyle(el).color), bg);
    const [hi, lo] = [lum(fg), lum(bg)].sort((a, b) => b - a);
    return (hi + .05) / (lo + .05);
  });
}"""

TOOLBAR_FOCUS = """() => {
  const style = getComputedStyle(document.activeElement);
  return {id: document.activeElement.id, outline: style.outlineStyle, width: parseFloat(style.outlineWidth)};
}"""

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


def test_run_button_text_has_aa_contrast(page):
    for ratio in page.evaluate(RUN_CONTRAST):
        assert ratio >= MIN_TEXT_CONTRAST


def test_run_button_stays_readable_while_hovered(page):
    page.hover("#btn-run")
    page.wait_for_timeout(250)
    for ratio in page.evaluate(RUN_CONTRAST):
        assert ratio >= MIN_TEXT_CONTRAST


def test_every_enabled_toolbar_button_is_reached_by_tab_with_a_focus_ring(page):
    wanted = set(page.evaluate("""() => [...document.querySelectorAll('.titlebar button')]
      .filter(b => !b.disabled && b.offsetParent).map(b => b.id)"""))
    page.focus("#btn-menu")
    seen = {"btn-menu": page.evaluate(TOOLBAR_FOCUS)}
    for _ in range(40):
        page.keyboard.press("Tab")
        focus = page.evaluate(TOOLBAR_FOCUS)
        if focus["id"] in wanted:
            seen[focus["id"]] = focus
    assert set(seen) == wanted
    for focus in seen.values():
        assert focus["outline"] != "none" and focus["width"] > 0, focus


@pytest.fixture
def phone(chromium, serve_editor):
    page = open_editor(chromium, serve_editor({"part.pxl": SOURCE}), "part.pxl", viewport=PHONE)
    yield page
    page.close()


def test_menu_button_has_an_accessible_name_on_a_phone(phone):
    assert phone.get_by_role("button", name="PixLang menu").count() == 1


def test_debugging_can_be_started_and_stepped_from_the_menu_on_a_phone(phone):
    assert not phone.locator("#btn-debug").is_visible()
    phone.click("#btn-menu")
    phone.get_by_role("menuitem", name="Start debugging").click()
    phone.wait_for_selector("#app[data-debug=paused]")
    line = phone.inner_text("#dbg-status-title")
    phone.click("#btn-menu")
    phone.get_by_role("menuitem", name="Step Over").click()
    phone.wait_for_function("t => document.querySelector('#dbg-status-title').textContent !== t", arg=line)
    phone.click("#btn-menu")
    phone.get_by_role("menuitem", name="Stop debugging").click()
    phone.wait_for_selector("#app[data-debug=stopped]")


def test_phone_bottom_bar_is_a_navigation_landmark_holding_the_tab_list(phone):
    landmark = phone.get_by_role("navigation", name="Views")
    assert landmark.count() == 1
    tablist = landmark.get_by_role("tablist")
    assert tablist.count() == 1
    tabs = tablist.get_by_role("tab")
    assert [t.strip() for t in tabs.all_inner_texts()] == ["Files", "Code", "Preview", "Flow", "Problems"]
    assert tabs.nth(1).get_attribute("aria-selected") == "true"


def test_phone_bottom_bar_arrow_keys_move_between_views(phone):
    phone.focus(".mobile-tablist [data-view=code]")
    phone.keyboard.press("ArrowRight")
    assert phone.evaluate("document.activeElement.dataset.view") == "preview"
    assert phone.get_attribute("#app", "data-view") == "preview"
    phone.keyboard.press("End")
    assert phone.get_attribute("#app", "data-view") == "problems"
    phone.keyboard.press("Home")
    assert phone.get_attribute("#app", "data-view") == "files"
    assert phone.get_attribute(".mobile-tablist [data-view=files]", "aria-selected") == "true"


def test_menu_sits_inside_a_landmark(page):
    assert page.evaluate("!!document.querySelector('header[role=banner] #app-menu')")


def test_source_editor_declares_its_focusability(page):
    # axe does not count contenteditable as focusable and flags the scroller of a long document.
    assert page.get_attribute(".cm-content", "tabindex") == "0"
