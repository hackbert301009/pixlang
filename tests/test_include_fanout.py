"""INCLUDE fan-out costs work in the size of the result, not exponentially in the bytes of the files."""
import threading
import time

import pytest

from pixlang.commands.cancel import CANCEL_KEY, RunCancelled
from pixlang.linker import MAX_INCLUDE_SPLICES, MAX_INCLUDE_STATEMENTS, Linker, link
from pixlang.parser.ast_nodes import SetVar, walk_statements

FAN_OUT = 10
TIME_BOUND_S = 5.0


def write_fan_out(tmp_path, depth):
    """f0..f(depth-1): each file includes the next ten times, the last sets a variable."""
    for i in range(depth):
        body = (f'INCLUDE "f{i + 1}.pxl"\n' * FAN_OUT) if i + 1 < depth else "SET x 1\n"
        (tmp_path / f"f{i}.pxl").write_text(body)
    entry = tmp_path / "main.pxl"
    entry.write_text('INCLUDE "f0.pxl"\n')
    return entry


def limit_errors(program):
    return [d for d in program.errors if d.code == "LNK020"]


def test_a_fan_out_tree_stops_at_the_limit_quickly(tmp_path):
    entry = write_fan_out(tmp_path, 7)
    start = time.perf_counter()
    program = Linker().link(entry, raise_on_error=False)
    assert time.perf_counter() - start < TIME_BOUND_S
    [diag] = limit_errors(program)
    assert str(MAX_INCLUDE_SPLICES) in diag.message
    assert "f0.pxl" in diag.message and "f1.pxl" in diag.message
    assert diag.file is not None and diag.line >= 1


def test_a_fan_out_within_the_limits_still_links(tmp_path):
    program = Linker().link(write_fan_out(tmp_path, 4), raise_on_error=False)
    assert not program.errors
    assert len(program.body) == FAN_OUT ** 3


def test_the_lint_path_reports_the_limit_quickly(tmp_path):
    from pixlang.linter import Linter
    entry = write_fan_out(tmp_path, 7)
    start = time.perf_counter()
    diagnostics = Linter().lint_file(entry)
    assert time.perf_counter() - start < TIME_BOUND_S
    assert "LNK020" in {d.code for d in diagnostics}


def test_the_statement_total_is_limited_before_the_copies_are_made(tmp_path):
    big = MAX_INCLUDE_STATEMENTS // 200 + 1
    (tmp_path / "big.pxl").write_text("SET v 1\n" * big)
    copies = 250
    assert copies * big > MAX_INCLUDE_STATEMENTS and copies < MAX_INCLUDE_SPLICES
    entry = tmp_path / "main.pxl"
    entry.write_text('INCLUDE "big.pxl"\n' * copies)
    program = Linker().link(entry, raise_on_error=False)
    [diag] = limit_errors(program)
    assert str(MAX_INCLUDE_STATEMENTS) in diag.message
    assert len(program.body) <= MAX_INCLUDE_STATEMENTS


def test_a_cancelled_run_stops_the_linker(tmp_path):
    entry = write_fan_out(tmp_path, 3)
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(RunCancelled):
        Linker(ctx={CANCEL_KEY: cancel}).link(entry, raise_on_error=False)


def test_a_file_included_many_times_keeps_every_statement_and_location(tmp_path):
    (tmp_path / "part.pxl").write_text("SET a 1\nREPEAT 2\n  SET b 2\nEND\n")
    entry = tmp_path / "main.pxl"
    entry.write_text('INCLUDE "part.pxl"\n' * 50)
    program = link(entry)
    assert len(program.body) == 100
    part = str((tmp_path / "part.pxl").resolve())
    for stmt in program.body[::2]:
        assert (stmt.file, stmt.line) == (part, 1)
    for block in program.body[1::2]:
        assert (block.file, block.line) == (part, 2)
        assert block.body[0].line == 3
    nodes = [s for s in walk_statements(program.body) if isinstance(s, SetVar)]
    assert len({id(n) for n in nodes}) == len(nodes) == 100


def test_an_include_inside_a_block_is_spliced_from_a_fresh_copy_each_time(tmp_path):
    (tmp_path / "part.pxl").write_text("SET a 1\n")
    entry = tmp_path / "main.pxl"
    entry.write_text('REPEAT 2\n  INCLUDE "part.pxl"\nEND\nIF 1\n  INCLUDE "part.pxl"\nENDIF\n')
    program = link(entry)
    first, second = program.body[0].body[0], program.body[1].body[0]
    assert first is not second and first.file == second.file
