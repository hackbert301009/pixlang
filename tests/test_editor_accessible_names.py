"""Label in Name (WCAG 2.5.3): a control's accessible name starts with the text it shows.

Speech-input users say the words they see; a name that opens with "Line 3 ·" or a
severity makes "click BLUR" miss. Extra context belongs after the visible text.
"""
from __future__ import annotations

import re

import pytest
from conftest import open_editor

SOURCE = (
    'ALLOC img 60 40 1 u8 90\n'
    'USE img\n'
    'SET n 5\n'
    'BLUR 3\n'
    'BLUR 3\n'
    'REPEAT 2\n'
    '    THRESHOLD 100\n'
    'END\n'
    'CHECK $n < 3 "n too big ($n)"\n'
    'CHECK $n > 1 "fine"\n'
    'FOO 1\n'
)

VISIBLE_TEXT = """el => {
  const parts = [];
  const walk = document.createTreeWalker(el, NodeFilter.SHOW_TEXT);
  for (let node = walk.nextNode(); node; node = walk.nextNode()) {
    if (node.parentElement.closest('title, .sr-only, [aria-hidden=true]')) continue;
    const text = node.textContent.trim();
    if (text) parts.push(text);
  }
  return parts.join(' ');
}"""

SNAPSHOT_TRIES = 30
PLAIN = re.compile(r'^- \w+ "((?:[^"\\]|\\.)*)"(?::.*)?$')
QUOTED = re.compile(r"^- '\w+ \"(.*)\"'(?::.*)?$")


def squash(text):
    return " ".join(text.split())


def accessible_name(locator):
    snapshot = ""
    for _ in range(SNAPSHOT_TRIES):
        # The flow chart redraws once more after a run; a node caught mid-redraw has no snapshot yet.
        snapshot = locator.aria_snapshot().strip()
        if snapshot:
            break
        locator.page.wait_for_timeout(100)
    line = snapshot.splitlines()[0]
    quoted = QUOTED.match(line)
    if quoted:
        return squash(quoted.group(1).replace("''", "'"))
    plain = PLAIN.match(line)
    assert plain, line
    return squash(plain.group(1).replace('\\"', '"'))


def shown_at_start(visible, name):
    """A node too narrow for its text shows an ellipsis; the name keeps the full words."""
    pattern = ".*?".join(re.escape(part) for part in visible.split("…"))
    return re.match(pattern, name) is not None


def assert_names_start_with_visible_text(locator, minimum):
    count = locator.count()
    assert count >= minimum
    for i in range(count):
        item = locator.nth(i)
        visible = squash(item.evaluate(VISIBLE_TEXT))
        name = accessible_name(item)
        assert visible and shown_at_start(visible, name), f"{name!r} does not start with {visible!r}"


@pytest.fixture(params=["dark", "light"])
def page(request, chromium, serve_editor):
    page = open_editor(chromium, serve_editor({"part.pxl": SOURCE}), "part.pxl", theme=request.param)
    page.click("#btn-run")
    page.wait_for_selector("#badge-results:not([hidden])")
    page.wait_for_selector("#flow-svg .fn[data-line='4'][aria-label*='ran']")
    yield page
    page.close()


def test_flow_nodes_are_named_by_their_visible_text_first(page):
    nodes = page.locator("#flow-svg .fn")
    assert_names_start_with_visible_text(nodes, 8)


def test_a_flow_node_name_adds_category_and_status_after_the_text(page):
    blur = page.locator(".fn[data-line='4']")
    name = accessible_name(blur)
    assert name.startswith("BLUR 3")
    assert re.search(r"filter", name, re.I) and "ran" in name and "line 4" in name.lower()


def test_problem_rows_are_named_by_their_visible_text_first(page):
    page.click("#tab-problems")
    assert_names_start_with_visible_text(page.locator("#bp-problems .problem"), 3)


def test_every_problem_severity_is_covered(page):
    page.click("#tab-problems")
    severities = {c for row in page.locator("#bp-problems .problem").all()
                  for c in ("error", "warning", "info", "runtime") if c in (row.get_attribute("class") or "")}
    assert severities >= {"error", "info", "runtime"}


def test_a_problem_row_still_reports_its_severity(page):
    page.click("#tab-problems")
    row = page.locator("#bp-problems .problem.info").first
    assert "info" in accessible_name(row)


def test_check_rows_are_named_by_their_visible_text_first(page):
    page.click("#tab-results")
    assert_names_start_with_visible_text(page.locator("#bp-results .check-row"), 2)


def test_problem_counter_reports_both_counts_in_its_name(page):
    name = accessible_name(page.locator("#btn-diag"))
    assert re.search(r"\d+ errors?", name) and re.search(r"\d+ warnings?", name)

