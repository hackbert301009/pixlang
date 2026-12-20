"""Hovering an argument, or typing in a call, explains the parameter it fills."""
from __future__ import annotations

import pytest
from conftest import open_editor

pytest.importorskip("flask")

SOURCE = """LOAD "in.png"
FUNC GRID(cols, rows=4)
    PRINT_INFO
ENDFUNC
THRESHOLD 120 inv
CALIPER 10 20 30 40 \\
    polarity=dark_to_bright min_edges=0
GRID 2 rows=3
SET size 3
"""
THRESHOLD_LINE, CALIPER_LINE, CONTINUED_LINE, GRID_LINE, SET_LINE = 5, 6, 7, 8, 9


def hover_card(page, selector):
    page.hover(selector)
    page.wait_for_selector(".px-doc")
    return page.inner_text(".px-doc")


@pytest.fixture
def page(chromium, serve_editor):
    page = open_editor(chromium, serve_editor({"p.pxl": SOURCE}), "p.pxl")
    yield page
    assert page.script_errors == []
    page.close()


def test_hovering_a_positional_argument_explains_its_parameter(page):
    card = hover_card(page, f".cm-line:nth-child({THRESHOLD_LINE}) >> text=inv")
    assert "mode" in card and "default \"binary\"" in card and "str" in card
    assert "bright_to_dark" not in card
    assert page.locator(".px-doc-choices .is-default").inner_text() == "binary"
    assert "what happens to pixels above and below the level" in card


def test_hovering_a_number_shows_its_unit_and_description(page):
    card = hover_card(page, f".cm-line:nth-child({CALIPER_LINE}) >> text=20")
    assert card.splitlines()[0] == "y"
    assert "int" in card and "required" in card and "px" in card
    assert "top edge of the search rectangle" in card
    assert page.locator(".px-doc-active").inner_text() == "<y>"


def test_hovering_the_value_of_a_named_argument_explains_the_name(page):
    card = hover_card(page, f".cm-line:nth-child({CONTINUED_LINE}) >> text=dark_to_bright")
    assert "polarity" in card and "dark_to_bright" in card and "default \"any\"" in card


def test_hovering_a_func_argument_shows_the_declared_default(page):
    card = hover_card(page, f".cm-line:nth-child({GRID_LINE}) >> text=rows")
    assert "rows" in card and "default 4" in card and "FUNC GRID" in card
    assert page.locator(".px-doc-active").inner_text() == "[rows=4]"


def test_hovering_a_func_name_lists_its_parameters(page):
    card = hover_card(page, f".cm-line:nth-child({GRID_LINE}) >> text=GRID")
    assert "cols" in card and "rows" in card


def test_other_statements_have_no_parameter_help(page):
    page.hover(f".cm-line:nth-child({SET_LINE}) >> text=size")
    page.wait_for_timeout(700)
    assert page.locator(".px-doc").count() == 0


def type_at_end(page, text):
    page.click(".cm-content")
    page.keyboard.press("Control+End")
    page.keyboard.type(text)


def signature(page):
    page.wait_for_selector(".px-doc-compact")
    return page.locator(".px-doc-compact .px-doc-active").inner_text()


def test_typing_in_a_call_marks_the_parameter_being_filled(page):
    type_at_end(page, "CALIPER 1 2 ")
    assert signature(page) == "<w>"
    assert "width of the search rectangle" in page.inner_text(".px-doc-compact")
    page.keyboard.type("3 4 5")
    page.wait_for_function("document.querySelector('.px-doc-compact .px-doc-active')"
                           ".textContent.startsWith('[direction')")
    assert page.locator(".px-doc-compact .px-doc-choices").inner_text().split() == ["h", "v"]


def test_a_name_being_typed_marks_that_parameter(page):
    type_at_end(page, "CALIPER 1 2 3 4 pol")
    assert signature(page).startswith("[polarity")


def test_signature_help_goes_away_on_escape_and_in_comments(page):
    type_at_end(page, "BLUR ")
    assert signature(page) == "[ksize=5]"
    page.keyboard.press("Escape")
    page.wait_for_selector(".px-doc-compact", state="detached")
    page.keyboard.type("# note ")
    page.wait_for_timeout(400)
    assert page.locator(".px-doc-compact").count() == 0


def test_signature_help_is_not_shown_on_the_command_word_itself(page):
    type_at_end(page, "BLU")
    page.wait_for_timeout(400)
    assert page.locator(".px-doc-compact").count() == 0


@pytest.mark.parametrize("theme", ["dark", "light"])
def test_the_card_fits_a_phone_screen(chromium, serve_editor, theme):
    page = open_editor(chromium, serve_editor({"p.pxl": SOURCE}), "p.pxl",
                       theme=theme, viewport=(390, 780))
    card = hover_card(page, f".cm-line:nth-child({CALIPER_LINE}) >> text=20")
    assert "top edge" in card
    box = page.locator(".cm-tooltip:has(.px-doc)").bounding_box()
    assert box["x"] >= 0 and box["x"] + box["width"] <= 390
    page.close()
