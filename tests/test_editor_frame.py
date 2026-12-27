"""The editor draws FRAME as a block, understands it in the editor and shows it while debugging."""
from __future__ import annotations

import time

import pytest
from conftest import open_editor

pytest.importorskip("flask")

from pixlang.editor.server import create_app  # noqa: E402

TOKEN = "frame-token"
CODE = """\
LOAD "a.png"
FRAME 10 20
    ROI 1 2 3 4
        BLUR 3
    ROI_RESET
END
"""


@pytest.fixture
def app(tmp_path):
    app = create_app(tmp_path, token=TOKEN, run_timeout=5.0)
    app.config["TESTING"] = True
    yield app
    app.config["PIXLANG_DEBUG"].stop_all()


@pytest.fixture
def client(app):
    with app.test_client() as c:
        c.environ_base["HTTP_X_PIXLANG_TOKEN"] = TOKEN
        yield c


def test_flow_tree_has_a_frame_block_with_its_body(client):
    tree = client.post("/api/parse", json={"code": CODE}).get_json()["tree"]
    frame = tree[1]
    assert (frame["kind"], frame["type"], frame["name"]) == ("block", "frame", "FRAME")
    assert frame["args"] == "10 20" and frame["footer"] == "END" and frame["line"] == 2
    (body,) = frame["branches"]
    assert [i["name"] for i in body["items"]] == ["ROI"]
    assert body["items"][0]["branches"][0]["items"][0]["name"] == "BLUR"


def test_flow_node_shows_the_origin_expressions(client):
    code = "FRAME $tpl_x ($tpl_y + 5)\nEND\n"
    (frame,) = client.post("/api/parse", json={"code": code}).get_json()["tree"]
    assert frame["args"] == "$tpl_x ($tpl_y + 5)"


def test_flow_node_shows_the_angle(client):
    code = "FRAME $rect_cx $rect_cy angle=$rect_angle\nEND\nFRAME 1 2 angle=0\nEND\n"
    tree = client.post("/api/parse", json={"code": code}).get_json()["tree"]
    assert [n["args"] for n in tree] == ["$rect_cx $rect_cy angle=$rect_angle", "1 2"]


def test_language_lists_frame_as_a_keyword(client):
    assert "FRAME" in client.get("/api/language").get_json()["keywords"]


def test_a_third_argument_is_a_parse_error_with_a_position(client):
    reply = client.post("/api/parse", json={"code": "FRAME 1 2 30\nEND\n"}).get_json()
    assert "FRAME x y angle=30" in str(reply)


def start(client, code):
    reply = client.post("/api/debug/start", json={"code": code})
    assert reply.status_code == 200, reply.get_json()
    return reply.get_json()


def step(client, snap):
    sid = snap["session_id"]
    assert client.post(f"/api/debug/{sid}/control", json={"action": "step_into"}).status_code == 200
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
        reply = client.get(f"/api/debug/{sid}/state?wait={snap['seq']}&timeout=1").get_json()
        if reply["seq"] != snap["seq"]:
            return reply
    raise AssertionError("the debugger did not move")


def run_to_line(client, code, line):
    snap = start(client, code)
    for _ in range(20):
        if (snap.get("location") or {}).get("line") == line:
            return snap
        snap = step(client, snap)
    raise AssertionError(f"never reached line {line}")


def test_debugger_lists_the_frames_the_paused_line_is_inside(client):
    code = "FRAME 10 20\n  FRAME 1.5 2\n    SET a 1\n  END\nEND\nSET b 2\n"
    snap = run_to_line(client, code, 3)
    frames = snap["variables"]["coordinate_frames"]
    assert [(f["type"], f["value"]) for f in frames] == [
        ("frame", "origin (10, 20)"), ("frame", "origin (11.5, 22)")]


def test_debugger_shows_the_angle_of_a_rotated_frame(client):
    code = "FRAME 10 20 angle=30\n  FRAME 1 0 angle=15\n    SET a 1\n  END\nEND\nSET b 2\n"
    snap = run_to_line(client, code, 3)
    values = [f["value"] for f in snap["variables"]["coordinate_frames"]]
    assert values[0] == "origin (10, 20), angle 30°"
    assert values[1].endswith(", angle 45°") and values[1].startswith("origin (10.8")


def test_debugger_lists_none_outside_a_frame(client):
    code = "FRAME 10 20\n  SET a 1\nEND\nSET b 2\n"
    snap = run_to_line(client, code, 4)
    assert snap["variables"]["coordinate_frames"] == []


def test_debugger_marks_a_roi_inside_a_frame_as_its_own_coordinates(client):
    code = "ALLOC img 50 50 1 u8 0\nUSE img\nFRAME 5 5\n  ROI 1 1 10 10\n    SET a 1\n  ROI_RESET\nEND\n"
    snap = run_to_line(client, code, 5)
    assert [f["type"] for f in snap["variables"]["coordinate_frames"]] == ["frame", "region"]


def test_debugger_keeps_the_frames_when_the_run_fails(client):
    code = 'FRAME 10 20\n  LOAD "does-not-exist.png"\nEND\n'
    snap = start(client, code)
    for _ in range(10):
        if snap["state"] in ("error", "finished"):
            break
        snap = step(client, snap)
    assert snap["state"] == "error"
    assert [f["value"] for f in snap["variables"]["coordinate_frames"]] == ["origin (10, 20)"]


def test_typing_a_frame_indents_its_body(chromium, serve_editor):
    page = open_editor(chromium, serve_editor({"p.pxl": 'LOAD "a.png"\n'}), "p.pxl")
    page.click(".cm-content")
    page.keyboard.press("Control+End")
    page.keyboard.type("FRAME 1 2\nBLUR 3")
    lines = page.locator(".cm-line").all_inner_texts()
    assert lines[-1].replace("\xa0", " ") == "    BLUR 3"
    page.close()


def test_frame_is_drawn_in_the_flow_diagram(chromium, serve_editor):
    page = open_editor(chromium, serve_editor({"p.pxl": CODE}), "p.pxl")
    page.wait_for_selector(".fb-frame")
    texts = page.locator(".flow-pane svg text").all_text_contents()
    assert "FRAME 10 20" in texts and "END" in texts and "ROI_RESET" in texts
    assert page.script_errors == []
    page.close()
