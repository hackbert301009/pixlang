"""Generic flow tree of the editor."""
from __future__ import annotations

import pytest

pytest.importorskip("flask")
from pixlang.editor import server as srv  # noqa: E402
from pixlang.editor.server import create_app  # noqa: E402

TOKEN = "test-token-123"


@pytest.fixture
def ws(tmp_path):
    root = tmp_path / "ws"
    root.mkdir()
    return root


@pytest.fixture
def app(ws):
    a = create_app(ws, token=TOKEN, run_timeout=5.0)
    a.config["TESTING"] = True
    return a


@pytest.fixture
def client(app):
    with app.test_client() as c:
        c.environ_base["HTTP_X_PIXLANG_TOKEN"] = TOKEN
        yield c


class TestFlowTree:
    def test_func_block_shows_parameters_with_their_defaults(self, client):
        code = 'FUNC GRID(cols, rows=2 * 3, tag="x")\n    PRINT_INFO\nENDFUNC\n'
        d = client.post("/api/parse", json={"code": code}).get_json()
        assert d["tree"][0]["args"] == 'GRID(cols, rows=(2 * 3), tag="x")'

    def test_labels_have_no_python_repr(self, client):
        code = 'SET w 640\nSET m "x"\nRESIZE $w h\nIF m == "x"\nBLUR 3\nENDIF\n'
        d = client.post("/api/parse", json={"code": code}).get_json()
        text = str(d["tree"]) + str(d["nodes"])
        assert "VarRef" not in text and "BareIdent" not in text
        resize = d["tree"][2]
        assert resize["args"] == "$w h"
        assert d["tree"][1]["args"] == 'm = "x"'

    def test_nested_blocks(self, client):
        code = "REPEAT 2\nIF a == 1\nBLUR 3\nENDIF\nEND\n"
        tree = client.post("/api/parse", json={"code": code}).get_json()["tree"]
        rep = tree[0]
        assert rep["kind"] == "block" and rep["loop"]
        inner = rep["branches"][0]["items"][0]
        assert inner["type"] == "if"
        assert [b["label"] for b in inner["branches"]] == ["then", "else"]
        assert inner["branches"][0]["items"][0]["name"] == "BLUR"

    def test_generic_unknown_node(self):
        from dataclasses import dataclass, field
        from typing import Any, List

        from pixlang.parser.ast_nodes import ASTNode, Command, VarRef

        @dataclass
        class WhileBlock(ASTNode):
            cond: Any = None
            body: List[Any] = field(default_factory=list)

        @dataclass
        class BinOp(ASTNode):
            op: str = "<"
            left: Any = None
            right: Any = None

        node = WhileBlock(line=1, cond=BinOp(op="<", left=VarRef(var_name="i"), right=10),
                          body=[Command(name="BLUR", args=[3], line=2)])
        item = srv.FlowBuilder().tree([node])[0]
        assert item["name"] == "WHILE"
        assert item["args"] == "$i < 10"
        assert item["loop"] is True
        assert item["branches"][0]["items"][0]["name"] == "BLUR"

    def test_fmt_value(self):
        from pixlang.parser.ast_nodes import BareIdent, VarRef
        assert srv.fmt_value(VarRef(var_name="x")) == "$x"
        assert srv.fmt_value(BareIdent(name="jet")) == "jet"
        assert srv.fmt_value('a"b') == '"a\\"b"'
        assert srv.fmt_value(1.5) == "1.5"
