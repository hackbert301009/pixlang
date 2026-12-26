"""The editor shows, completes and explains named arguments."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest
from conftest import open_editor

pytest.importorskip("flask")

from pixlang.editor.server import create_app  # noqa: E402

HERE = Path(__file__).resolve().parent
STATIC_JS = HERE.parent / "pixlang" / "editor" / "static" / "js"
TOKEN = "named-args-token"
SOURCE = 'LOAD "in.png"\nCALIPER 0 0 10 10 polarity=dark_to_bright min_edges=0\n'


@pytest.fixture
def client(tmp_path):
    app = create_app(tmp_path, token=TOKEN)
    with app.test_client() as c:
        c.environ_base["HTTP_X_PIXLANG_TOKEN"] = TOKEN
        yield c


def test_flow_node_shows_named_arguments_after_the_positional_ones(client):
    tree = client.post("/api/parse", json={"code": SOURCE}).get_json()["tree"]
    assert tree[1]["args"] == "0 0 10 10 polarity=dark_to_bright min_edges=0"


def test_flow_node_with_only_names(client):
    tree = client.post("/api/parse", json={"code": "RESIZE height=$h width=4\n"}).get_json()["tree"]
    assert tree[0]["args"] == "height=$h width=4"


def test_lint_reports_an_unknown_name_with_its_column(client):
    issues = client.post("/api/lint", json={"code": "LOAD \"a.png\"\nBLUR ksiz=3\n"}).get_json()["issues"]
    (bad,) = [i for i in issues if i["code"] == "PX017"]
    assert (bad["line"], bad["col"]) == (2, 6)
    assert "Did you mean: ksize?" in bad["message"]


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_call_context_helpers():
    done = subprocess.run(
        ["node", str(HERE / "js" / "call_context.mjs"), str(STATIC_JS / "callcontext.js")],
        capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr or done.stdout


def labels(page, expect=None):
    """The offered completions; with *expect*, wait until the list has caught up with the typing.

    The popup appears before it is filtered for the last typed character, so a read right after
    it shows can still be the list for the previous prefix. A label that is in both the old and
    the new list is no proof of the filter having run, so the list must also hold still.
    """
    page.wait_for_selector(".cm-tooltip-autocomplete")
    items = page.locator(".cm-tooltip-autocomplete .cm-completionLabel")
    if expect is None:
        return items.all_inner_texts()
    items.filter(has_text=expect).first.wait_for(timeout=10_000)
    previous = None
    for _ in range(100):
        current = items.all_inner_texts()
        if current == previous:
            return current
        previous = current
        page.wait_for_timeout(50)
    return previous


def type_at_end(page, text):
    page.click(".cm-content")
    page.keyboard.press("Control+End")
    page.keyboard.type(text)


def test_parameters_still_free_are_offered_as_names(chromium, serve_editor):
    page = open_editor(chromium, serve_editor({"p.pxl": SOURCE}), "p.pxl")
    type_at_end(page, "CALIPER 1 2 3 4 pol")
    offered = labels(page, expect="polarity=")
    assert "polarity=" in offered
    assert "x=" not in offered and "w=" not in offered
    assert page.script_errors == []
    page.close()


def test_a_parameter_already_named_is_not_offered_again(chromium, serve_editor):
    page = open_editor(chromium, serve_editor({"p.pxl": SOURCE}), "p.pxl")
    type_at_end(page, "CALIPER 1 2 3 4 polarity=any min")
    offered = labels(page, expect="min_edges=")
    assert "min_edges=" in offered and "polarity=" not in offered
    page.close()


def test_names_continue_on_the_next_line_of_a_call(chromium, serve_editor):
    page = open_editor(chromium, serve_editor({"p.pxl": SOURCE}), "p.pxl")
    type_at_end(page, "CALIPER 1 2 3 4 polarity=any \\\n  thr")
    assert "threshold=" in labels(page, expect="threshold=")
    page.close()


def test_func_parameters_are_offered_as_names(chromium, serve_editor):
    source = "FUNC GRID(cols, rows)\n    PRINT_INFO\nENDFUNC\n"
    page = open_editor(chromium, serve_editor({"p.pxl": source}), "p.pxl")
    type_at_end(page, "GRID cols=2 ro")
    assert "rows=" in labels(page, expect="rows=")
    page.close()


def test_func_parameters_with_defaults_are_offered_as_names(chromium, serve_editor):
    source = "FUNC GRID(cols, rows=2 * 3, tag=\"a, b\")\n    PRINT_INFO\nENDFUNC\n"
    page = open_editor(chromium, serve_editor({"p.pxl": source}), "p.pxl")
    type_at_end(page, "GRID cols=2 ta")
    assert "tag=" in labels(page, expect="tag=")
    page.close()
    page = open_editor(chromium, serve_editor({"p.pxl": source}), "p.pxl")
    type_at_end(page, "GRID cols=2 ro")
    assert "rows=" in labels(page, expect="rows=")
    page.close()


def test_variables_written_through_a_named_prefix_are_offered(chromium, serve_editor):
    page = open_editor(chromium, serve_editor({"p.pxl": 'LOAD "in.png"\nSTATS prefix=cam\n'}), "p.pxl")
    type_at_end(page, "SET y $cam_")
    assert "$cam_mean" in labels(page, expect="$cam_mean")
    page.close()


def test_hovering_a_parameter_name_explains_it(chromium, serve_editor):
    page = open_editor(chromium, serve_editor({"p.pxl": SOURCE}), "p.pxl")
    page.hover(".cm-line:nth-child(2) >> text=min_edges")
    page.wait_for_selector(".px-doc")
    card = page.inner_text(".px-doc")
    assert "min_edges=" in card and "CALIPER" in card and "default 1" in card
    page.close()
