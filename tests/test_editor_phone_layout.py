"""Every view of the single-column phone layout shows its content."""
from __future__ import annotations

import pytest
from conftest import open_editor

SOURCE = ('ALLOC img 30 20 1 u8 90\nUSE img\nMEASURE w width px\n'
          'CHECK $w == 31 "width $w"\nBLUR 3\nBLUR 3\n')
PHONES = [(390, 844), (320, 568)]
MOBILE_VIEWS = {"files": "#side-files", "code": ".cm-content", "preview": ".preview-pane",
                "flow": ".flow-pane", "problems": "#bp-problems"}
BOTTOM_TABS = ("problems", "results", "output", "timing")
MIN_VISIBLE_PX = 40


def box(page, selector):
    handle = page.locator(selector).first
    assert handle.is_visible(), f"{selector} is not visible"
    return handle.bounding_box()


def fits_width(page):
    return page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")


@pytest.fixture
def phone(chromium, serve_editor, request):
    width, height = request.param
    page = open_editor(chromium, serve_editor({"part.pxl": SOURCE}), "part.pxl",
                       viewport=(width, height))
    page.click("#btn-run")
    page.wait_for_selector("#badge-results:not([hidden])", state="attached", timeout=15000)
    yield page
    page.close()


@pytest.mark.parametrize("phone", PHONES, indirect=True, ids=lambda size: f"{size[0]}x{size[1]}")
@pytest.mark.parametrize("view", MOBILE_VIEWS)
def test_every_bottom_bar_view_has_visible_content(phone, view):
    phone.click(f".mobile-tabs [data-view={view}]")
    assert box(phone, MOBILE_VIEWS[view])["height"] > MIN_VISIBLE_PX
    assert fits_width(phone)
    assert phone.script_errors == []


@pytest.mark.parametrize("phone", PHONES, indirect=True, ids=lambda size: f"{size[0]}x{size[1]}")
@pytest.mark.parametrize("tab", BOTTOM_TABS)
def test_every_bottom_panel_tab_shows_its_text(phone, tab):
    phone.click(".mobile-tabs [data-view=problems]")
    phone.click(f"#tab-{tab}")
    assert box(phone, f"#bp-{tab}")["height"] > MIN_VISIBLE_PX
    assert phone.inner_text(f"#bp-{tab}").strip()
    assert fits_width(phone)
    assert phone.script_errors == []
