"""Failures that used to be swallowed by a blanket except still end the same way."""
from __future__ import annotations

import numpy as np
import pytest

from pixlang.commands import registry
from pixlang.commands.errors import CommandError
from pixlang.config import load_config
from pixlang.parser import parse
from pixlang.parser.ast_nodes import iter_child_bodies
from pixlang.plugins.loader import _read_toml, trust_from_config


@pytest.mark.parametrize("content", [b"this is = = not toml", b"\xff\xfe\x00bad bytes"])
def test_unreadable_config_warns_and_falls_back(tmp_path, content):
    (tmp_path / "pixlang.toml").write_bytes(content)
    with pytest.warns(UserWarning, match="Could not parse pixlang.toml"):
        cfg = load_config(tmp_path / "x.pxl")
    assert cfg.plugins is True


def test_plugin_trust_ignores_a_broken_config(tmp_path):
    (tmp_path / "pixlang.toml").write_bytes(b"[plugins\ntrust_local = ")
    assert _read_toml(tmp_path / "pixlang.toml") == {}
    assert trust_from_config(tmp_path) is False


def test_lut_reports_a_corrupt_table_as_a_command_error(tmp_path):
    table = tmp_path / "table.npy"
    table.write_bytes(b"not a numpy file")
    with pytest.raises(CommandError, match=r"^\[LUT\] cannot read"):
        registry.invoke("LUT", np.zeros((2, 2), np.uint8), [str(table)], {})


def test_lut_reports_a_missing_table(tmp_path):
    with pytest.raises(FileNotFoundError, match=r"\[LUT\] table not found"):
        registry.invoke("LUT", np.zeros((2, 2), np.uint8), [str(tmp_path / "none.npy")], {})


def test_child_bodies_of_each_block_kind():
    src = (
        "SET a 1\n"
        "IF $a == 1\n  SET b 1\nELIF $a == 2\n  SET b 2\nELSE\n  SET b 3\nENDIF\n"
        "REPEAT 2\n  SET c 1\nEND\n"
    )
    stmts = parse(src).commands
    assert list(iter_child_bodies(stmts[0])) == []
    assert [len(b) for b in iter_child_bodies(stmts[1])] == [1, 1, 1]
    assert [len(b) for b in iter_child_bodies(stmts[2])] == [1]
