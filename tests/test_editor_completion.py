"""Autocomplete offers the variables that commands declare they write, after the command."""
from __future__ import annotations

from conftest import open_editor

SOURCE = 'LOAD "in.png"\nCALIPER 0 0 10 10 h any 20 1 0\nSTATS cam\n'


def offered(page):
    page.wait_for_selector(".cm-tooltip-autocomplete")
    return page.locator(".cm-tooltip-autocomplete .cm-completionLabel").all_inner_texts()


def test_variables_written_by_earlier_commands_are_offered(chromium, serve_editor):
    page = open_editor(chromium, serve_editor({"p.pxl": SOURCE}), "p.pxl")
    page.click(".cm-content")
    page.keyboard.press("Control+End")
    page.keyboard.type("SET y $c")
    labels = offered(page)
    assert "$cal_n" in labels and "$cam_mean" in labels
    assert "$stats_mean" not in labels
    assert page.script_errors == []
    page.close()


def test_variables_of_a_command_further_down_are_not_offered(chromium, serve_editor):
    page = open_editor(chromium, serve_editor({"p.pxl": 'LOAD "in.png"\nFIT_CIRCLE\n'}), "p.pxl")
    page.click(".cm-content")
    page.keyboard.press("Control+Home")
    page.keyboard.press("End")
    page.keyboard.type("\nSET y $circle_")
    assert "$circle_r" not in offered(page)
    page.close()
