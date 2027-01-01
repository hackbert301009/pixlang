"""Step debugger across files: stepping into IMPORTed and INCLUDEd FUNCs,
file:line locations, breakpoints per file, imported sources and confinement."""
from __future__ import annotations

import json
import os
import time

import pytest
from helpers import symlink

pytest.importorskip("flask")

from pixlang.editor.server import create_app  # noqa: E402

TOKEN = "dbg-files-token"
FINAL = ("finished", "error", "stopped")
LIB_ID = "ws:lib/filters.pxl"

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


@pytest.fixture
def ws(tmp_path):
    root = tmp_path / "ws"
    root.mkdir()
    return root


def put(ws, files):
    for name, text in files.items():
        path = ws / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


@pytest.fixture
def client(ws):
    app = create_app(ws, token=TOKEN, run_timeout=5.0)
    app.config["TESTING"] = True
    with app.test_client() as c:
        c.environ_base["HTTP_X_PIXLANG_TOKEN"] = TOKEN
        yield c
    app.config["PIXLANG_DEBUG"].stop_all()


def start(client, code, **body):
    r = client.post("/api/debug/start", json={"code": code, **body})
    assert r.status_code == 200, r.get_json()
    return r.get_json()


def ctl(client, snap, action):
    r = client.post(f"/api/debug/{snap['session_id']}/control", json={"action": action})
    assert r.status_code == 200, r.get_json()
    return r.get_json()


def wait_for(client, snap, pred, timeout=8.0):
    deadline = time.monotonic() + timeout
    while not pred(snap):
        left = deadline - time.monotonic()
        assert left > 0, f"timed out; state={snap['state']} location={snap.get('location')}"
        r = client.get(f"/api/debug/{snap['session_id']}/state"
                       f"?wait={snap['seq']}&timeout={min(left, 2):.2f}")
        snap = r.get_json()
    return snap


def paused(client, snap):
    return wait_for(client, snap, lambda s: s["state"] in ("paused", *FINAL))


def step(client, snap, action):
    return paused(client, ctl(client, snap, action))


def where(snap):
    loc = snap["location"]
    return loc["file"], loc["line"]


def source(client, snap, file_id):
    return client.get(f"/api/debug/{snap['session_id']}/source", query_string={"file": file_id})


def debug_main(client, ws, files=None, **body):
    put(ws, {"main.pxl": MAIN, "lib/filters.pxl": LIB, **(files or {})})
    return start(client, (ws / "main.pxl").read_text(encoding="utf-8"), path="main.pxl", **body)


class TestStepping:

    def test_step_into_an_imported_expression_func(self, client, ws):
        snap = debug_main(client, ws, breakpoints=[4])
        assert snap["state"] == "paused" and where(snap) == (None, 4)
        snap = step(client, snap, "step_into")
        assert where(snap) == (LIB_ID, 7)
        top, caller = snap["stack"][0], snap["stack"][1]
        assert top["name"] == "level(v=1)" and top["file"] == LIB_ID and top["line"] == 7
        assert caller["name"] == "main" and caller["file"] is None and caller["line"] == 4
        assert snap["location"]["entry_site"]["line"] == 4

    def test_step_into_an_imported_command_func_and_out_again(self, client, ws):
        snap = debug_main(client, ws, breakpoints=[5])
        snap = step(client, snap, "step_into")
        assert where(snap) == (LIB_ID, 3)
        snap = step(client, snap, "step_over")
        assert where(snap) == (LIB_ID, 4)
        snap = step(client, snap, "step_out")
        assert where(snap) == (None, 6)

    def test_step_over_does_not_enter_an_imported_func(self, client, ws):
        snap = debug_main(client, ws, breakpoints=[5])
        snap = step(client, snap, "step_over")
        assert where(snap) == (None, 6)

    def test_step_out_of_an_expression_func_lands_after_the_calling_statement(self, client, ws):
        snap = debug_main(client, ws, breakpoints=[4])
        snap = step(client, snap, "step_into")
        snap = step(client, snap, "step_out")
        assert where(snap) == (None, 5)

    def test_module_initialisers_do_not_take_the_entry_stop(self, client, ws):
        snap = debug_main(client, ws)
        assert snap["reason"] == "entry" and where(snap) == (None, 2)

    def test_locals_of_the_callee_and_the_globals(self, client, ws):
        snap = debug_main(client, ws, breakpoints=[4])
        snap = step(client, snap, "step_into")
        snap = step(client, snap, "step_over")
        callee = {v["name"]: v["value"] for v in snap["variables"]["frames"][0]}
        assert callee == {"v": "1", "r": "2"}
        assert {v["name"] for v in snap["variables"]["globals"]} >= {"lib_k"}

    def test_watch_expressions_see_the_callee_frame(self, client, ws):
        snap = debug_main(client, ws, breakpoints=[4], watch=["$v + 10"])
        snap = step(client, snap, "step_into")
        assert snap["watch"][0]["value"] == "11"

    def test_a_breakpoint_in_the_entry_file_still_pauses_there(self, client, ws):
        snap = debug_main(client, ws, breakpoints=[6])
        assert where(snap) == (None, 6)

    def test_step_into_a_func_of_an_included_file(self, client, ws):
        put(ws, {"inc.pxl": "SET from_inc 1\nFUNC HELLO(n)\n    SET m $n\nENDFUNC\n"})
        code = 'INCLUDE "inc.pxl"\nHELLO 1\nSET z 1\n'
        snap = start(client, code, path="a.pxl", stop_on_entry=True)
        assert where(snap) == (None, 1)
        snap = step(client, snap, "step_into")
        assert where(snap) == ("ws:inc.pxl", 1)

    def test_step_over_an_include_skips_its_statements(self, client, ws):
        put(ws, {"inc.pxl": "SET from_inc 1\nSET also 2\n"})
        snap = start(client, 'INCLUDE "inc.pxl"\nSET z 1\n', path="a.pxl")
        snap = step(client, snap, "step_over")
        assert where(snap) == (None, 2)

    def test_step_out_of_an_included_file(self, client, ws):
        put(ws, {"inc.pxl": "SET from_inc 1\nSET also 2\n"})
        snap = start(client, 'INCLUDE "inc.pxl"\nSET z 1\n', path="a.pxl")
        snap = step(client, snap, "step_into")
        assert where(snap) == ("ws:inc.pxl", 1)
        snap = step(client, snap, "step_out")
        assert where(snap) == (None, 2)


class TestModulesTwice:
    CODE = """\
IMPORT "lib/filters.pxl" AS f
FROM "lib/filters.pxl" IMPORT level
ALLOC img 8 8 1 u8 9
USE img
SET a level(1)
SET b f.level(5)
"""

    def test_one_module_imported_under_two_names_is_one_file(self, client, ws):
        put(ws, {"lib/filters.pxl": LIB})
        snap = start(client, self.CODE, path="main.pxl", breakpoints=[5])
        snap = step(client, snap, "step_into")
        first = where(snap)
        snap = step(client, snap, "continue")  # no more pauses: finishes
        assert first == (LIB_ID, 7) and snap["state"] == "finished"

    def test_a_breakpoint_in_it_hits_for_each_caller(self, client, ws):
        put(ws, {"lib/filters.pxl": LIB})
        snap = start(client, self.CODE, path="main.pxl", stop_on_entry=False,
                     file_breakpoints={LIB_ID: [7]})
        hits = []
        while snap["state"] == "paused":
            hits.append((where(snap), snap["variables"]["frames"][0][0]["value"]))
            snap = step(client, snap, "continue")
        assert hits == [((LIB_ID, 7), "1"), ((LIB_ID, 7), "5")]

    def test_same_func_name_in_two_files_keeps_its_own_file(self, client, ws):
        put(ws, {"a/util.pxl": "EXPORT FUNC pick(v)\n    RETURN $v + 1\nENDFUNC\n",
                 "b/util.pxl": "EXPORT FUNC pick(v)\n    RETURN $v + 2\nENDFUNC\n"})
        code = ('IMPORT "a/util.pxl" AS a\nIMPORT "b/util.pxl" AS b\n'
                'FUNC pick(v)\n    RETURN $v + 3\nENDFUNC\n'
                'SET x a.pick(1)\nSET y b.pick(1)\nSET z pick(1)\n')
        snap = start(client, code, path="main.pxl", breakpoints=[6])
        seen = []
        for _ in range(3):
            snap = step(client, snap, "step_into")
            seen.append(where(snap))
            snap = step(client, snap, "step_out")
        assert seen == [("ws:a/util.pxl", 2), ("ws:b/util.pxl", 2), (None, 4)]
        names = {fid: f["path"] for fid, f in snap["files"].items()}
        assert names["ws:a/util.pxl"] == "a/util.pxl"
        assert names["ws:b/util.pxl"] == "b/util.pxl"


class TestFileBreakpoints:

    def test_breakpoint_in_an_imported_file_pauses_there(self, client, ws):
        snap = debug_main(client, ws, file_breakpoints={LIB_ID: [4]})
        assert snap["reason"] == "breakpoint" and where(snap) == (LIB_ID, 4)
        assert snap["variables"]["frames"][0][0]["name"] == "k"

    def test_breakpoints_of_files_the_program_never_links_keep_the_entry_stop(self, client, ws):
        put(ws, {"other.pxl": "SET x 1\n"})
        snap = debug_main(client, ws, file_breakpoints={"ws:other.pxl": [1]})
        assert snap["reason"] == "entry" and where(snap) == (None, 2)

    def test_an_explicit_entry_stop_wins_over_file_breakpoints(self, client, ws):
        snap = debug_main(client, ws, file_breakpoints={LIB_ID: [4]}, stop_on_entry=True)
        assert snap["reason"] == "entry"
        snap = step(client, snap, "continue")
        assert where(snap) == (LIB_ID, 4)

    def test_breakpoint_in_a_module_initialiser_pauses_before_the_edited_file_runs(self, client, ws):
        snap = debug_main(client, ws, file_breakpoints={LIB_ID: [1]})
        assert where(snap) == (LIB_ID, 1)
        assert [f["kind"] for f in snap["stack"]] == ["init", "main"]
        snap = step(client, snap, "continue")
        assert snap["state"] == "finished"

    def test_conditional_breakpoint_in_an_imported_file(self, client, ws):
        put(ws, {"main.pxl": MAIN.replace("SMOOTH 2", "SMOOTH 2\nSMOOTH 5"),
                 "lib/filters.pxl": LIB})
        snap = start(client, (ws / "main.pxl").read_text(encoding="utf-8"), path="main.pxl",
                     stop_on_entry=False,
                     file_breakpoints={LIB_ID: [{"line": 4, "condition": "$k == 5"}]})
        assert where(snap) == (LIB_ID, 4)
        assert snap["variables"]["frames"][0][0]["value"] == "5"

    def test_breakpoints_are_confirmed_per_file(self, client, ws):
        snap = debug_main(client, ws, file_breakpoints={LIB_ID: [3, 5, 99]})
        verified = {(b["file"], b["line"]): b["verified"] for b in snap["file_breakpoints"]}
        assert verified == {(LIB_ID, 3): True, (LIB_ID, 5): False, (LIB_ID, 99): False}

    def test_breakpoints_can_change_while_paused(self, client, ws):
        snap = debug_main(client, ws)
        r = client.post(f"/api/debug/{snap['session_id']}/breakpoints",
                        json={"breakpoints": [], "file_breakpoints": {LIB_ID: [7]}})
        assert r.status_code == 200
        snap = step(client, snap, "continue")
        assert where(snap) == (LIB_ID, 7)

    def test_leaving_file_breakpoints_out_keeps_them(self, client, ws):
        snap = debug_main(client, ws, file_breakpoints={LIB_ID: [7]})
        r = client.post(f"/api/debug/{snap['session_id']}/breakpoints", json={"breakpoints": [5]})
        assert [b["line"] for b in r.get_json()["file_breakpoints"]] == [7]

    def test_names_that_are_no_file_are_dropped_and_bad_shapes_refused(self, client, ws):
        put(ws, {"main.pxl": MAIN, "lib/filters.pxl": LIB})
        code = MAIN
        snap = start(client, code, path="main.pxl",
                     file_breakpoints={"ws:gone.pxl": [1], "ws:../x.pxl": [1], "nonsense": [1]})
        # a file that does not exist yet is kept: it may be linked later in the run
        assert [b["file"] for b in snap["file_breakpoints"]] == ["ws:gone.pxl"]
        for bad in ({"ws:lib/filters.pxl": "x"}, ["x"], {"ws:lib/filters.pxl": [0]}):
            r = client.post("/api/debug/start", json={"code": code, "file_breakpoints": bad})
            assert r.status_code == 400, bad


class TestErrorsInImportedFuncs:

    def test_the_error_points_at_the_imported_file_and_line(self, client, ws):
        lib = "EXPORT FUNC BAD()\n    SET fine 1\n    LOAD \"missing.png\"\nENDFUNC\n"
        put(ws, {"lib/bad.pxl": lib})
        code = 'FROM "lib/bad.pxl" IMPORT BAD\nBAD\n'
        snap = start(client, code, path="main.pxl", stop_on_entry=False)
        snap = wait_for(client, snap, lambda s: s["state"] in FINAL)
        assert snap["state"] == "error" and snap["reason"] == "error"
        assert where(snap) == ("ws:lib/bad.pxl", 3)
        assert [f["file"] for f in snap["stack"]] == ["ws:lib/bad.pxl", None]
        assert snap["result"]["error_info"]["file"] == "lib/bad.pxl"
        assert snap["result"]["error_info"]["file_line"] == 3


class TestSources:

    def test_an_imported_file_is_served_as_linked(self, client, ws):
        snap = debug_main(client, ws)
        r = source(client, snap, LIB_ID)
        assert r.status_code == 200
        assert r.get_json() == {"file": LIB_ID, "path": "lib/filters.pxl",
                                "name": "filters.pxl", "code": LIB}

    def test_the_text_is_the_linked_one_even_after_the_file_changed(self, client, ws):
        snap = debug_main(client, ws)
        (ws / "lib/filters.pxl").write_text("SET other 1\n")
        assert source(client, snap, LIB_ID).get_json()["code"] == LIB

    def test_files_the_linker_did_not_resolve_are_refused(self, client, ws):
        put(ws, {"unrelated.pxl": "SET x 1\n"})
        snap = debug_main(client, ws)
        for fid in ("ws:unrelated.pxl", "ws:main.pxl", "ws:lib/missing.pxl", "ws:lib",
                    "ws:../outside.pxl", "ws:/etc/passwd", "ro1:../outside.pxl", "ro9:x.pxl",
                    "/etc/passwd", "", "ws:", "ws:lib/../main.pxl"):
            assert source(client, snap, fid).status_code == 404, fid

    def test_token_and_session_are_required(self, client, ws):
        snap = debug_main(client, ws)
        url = f"/api/debug/{snap['session_id']}/source?file={LIB_ID}"
        with client.application.test_client() as anon:
            assert anon.get(url).status_code == 403
        assert client.get("/api/debug/" + "a" * 32 + "/source?file=x").status_code == 404


class TestConfinement:
    # A marker that cannot turn up by chance: the snapshot holds random hex ids and timings,
    # in which a short number such as 4242 appears about once in 400 runs.
    MARKER = "LEAKED-SECRET-MARKER"
    OUTSIDE = f'SET leaked 1\nEXPORT FUNC secret()\n    RETURN "{MARKER}"\nENDFUNC\n'

    def outside(self, ws):
        path = ws.parent / "outside.pxl"
        path.write_text(self.OUTSIDE)
        return path

    def run_to_end(self, client, code):
        snap = start(client, code, path="main.pxl", stop_on_entry=False)
        snap = wait_for(client, snap, lambda s: s["state"] in FINAL)
        assert snap["state"] == "error"
        return snap

    def test_a_dotdot_import_is_refused(self, client, ws):
        self.outside(ws)
        snap = self.run_to_end(client, 'FROM "../outside.pxl" IMPORT secret\nSET a secret()\n')
        assert "outside the editor workspace" in snap["result"]["error"]
        assert self.MARKER not in json.dumps(snap)

    @pytest.mark.skipif(not hasattr(os, "symlink"), reason="needs symlinks")
    def test_an_import_through_a_symlink_is_refused(self, client, ws):
        target = self.outside(ws)
        (ws / "lib").mkdir()
        symlink(target, ws / "lib" / "evil.pxl")
        snap = self.run_to_end(client, 'FROM "lib/evil.pxl" IMPORT secret\nSET a secret()\n')
        assert "outside the editor workspace" in snap["result"]["error"]
        assert source(client, snap, "ws:lib/evil.pxl").status_code == 404
        assert self.MARKER not in json.dumps(snap)

    @pytest.mark.skipif(not hasattr(os, "symlink"), reason="needs symlinks")
    def test_a_symlinked_file_is_never_served_even_when_asked_for_by_name(self, client, ws):
        target = self.outside(ws)
        symlink(target, ws / "evil.pxl")
        snap = debug_main(client, ws)
        for fid in ("ws:evil.pxl", "ro1:evil.pxl"):
            r = source(client, snap, fid)
            assert r.status_code == 404
            assert self.MARKER not in r.get_data(as_text=True)

    def test_an_include_outside_the_workspace_is_refused(self, client, ws):
        self.outside(ws)
        snap = self.run_to_end(client, 'INCLUDE "../outside.pxl"\n')
        assert "outside the editor workspace" in snap["result"]["error"]

    def test_breakpoints_for_files_outside_the_workspace_are_ignored(self, client, ws):
        self.outside(ws)
        snap = start(client, "SET a 1\n", path="main.pxl",
                     file_breakpoints={"ws:../outside.pxl": [1]})
        assert snap["file_breakpoints"] == []
