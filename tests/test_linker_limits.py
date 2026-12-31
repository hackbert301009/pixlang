"""A tree of thousands of IMPORTs must stop at a limit, not burn minutes of CPU."""
import pytest

from pixlang.linker import MAX_IMPORTS_PER_UNIT, MAX_LINKED_FILE_BYTES, MAX_LINKED_UNITS, Linker
from pixlang.parser.errors import PixLinkError

LEAF = "EXPORT FUNC f()\n  RETURN 1\nENDFUNC\n"


def codes(program):
    return {d.code for d in program.errors}


def test_one_module_importing_too_many_files_is_an_error(tmp_path):
    for i in range(MAX_IMPORTS_PER_UNIT + 1):
        (tmp_path / f"m{i}.pxl").write_text(LEAF)
    main = tmp_path / "main.pxl"
    main.write_text("".join(f'IMPORT "m{i}.pxl" AS a{i}\n' for i in range(MAX_IMPORTS_PER_UNIT + 1)))
    program = Linker().link(main, raise_on_error=False)
    assert "LNK016" in codes(program)
    assert str(MAX_IMPORTS_PER_UNIT) in next(d.message for d in program.errors if d.code == "LNK016")
    assert len(program.units) <= MAX_IMPORTS_PER_UNIT + 1


def test_a_tree_with_too_many_modules_stops_at_the_limit(tmp_path):
    per_mid = MAX_IMPORTS_PER_UNIT
    mids = MAX_LINKED_UNITS // per_mid + 2
    lines = []
    for m in range(mids):
        body = []
        for i in range(per_mid):
            (tmp_path / f"leaf_{m}_{i}.pxl").write_text(LEAF)
            body.append(f'IMPORT "leaf_{m}_{i}.pxl" AS l{i}\n')
        (tmp_path / f"mid{m}.pxl").write_text("".join(body))
        lines.append(f'IMPORT "mid{m}.pxl" AS m{m}\n')
    main = tmp_path / "main.pxl"
    main.write_text("".join(lines))
    program = Linker().link(main, raise_on_error=False)
    assert "LNK017" in codes(program)
    assert len(program.units) <= MAX_LINKED_UNITS


def test_an_imported_file_above_the_size_limit_is_an_error_and_not_read(tmp_path):
    big = tmp_path / "big.pxl"
    big.write_text(LEAF + "# padding\n" * (MAX_LINKED_FILE_BYTES // 10 + 10))
    main = tmp_path / "main.pxl"
    main.write_text('IMPORT "big.pxl" AS b\nSET x 1\n')
    program = Linker().link(main, raise_on_error=False)
    [diag] = [d for d in program.errors if d.code == "LNK019"]
    assert "big.pxl" in diag.message and "MiB" in diag.message and diag.line == 1
    assert str(big.resolve()) not in program.units


def test_an_included_file_above_the_size_limit_is_an_error(tmp_path):
    (tmp_path / "big.pxl").write_text("# padding\n" * (MAX_LINKED_FILE_BYTES // 10 + 10))
    main = tmp_path / "main.pxl"
    main.write_text('INCLUDE "big.pxl"\n')
    assert "LNK019" in codes(Linker().link(main, raise_on_error=False))


def test_the_entry_file_has_the_same_limit(tmp_path):
    main = tmp_path / "main.pxl"
    main.write_text("# padding\n" * (MAX_LINKED_FILE_BYTES // 10 + 10))
    with pytest.raises(PixLinkError, match="LNK019"):
        Linker().link(main)


def test_a_file_just_under_the_limit_links(tmp_path):
    lib = tmp_path / "lib.pxl"
    lib.write_bytes((LEAF + "#" * (MAX_LINKED_FILE_BYTES - len(LEAF) - 1)).encode())  # no CRLF growth
    main = tmp_path / "main.pxl"
    main.write_text('IMPORT "lib.pxl" AS l\n')
    assert not Linker().link(main, raise_on_error=False).errors


def test_a_run_refuses_an_oversized_include(tmp_path):
    from pixlang.commands import registry
    from pixlang.executor.engine import Executor
    from pixlang.parser import parse

    (tmp_path / "big.pxl").write_text("# padding\n" * (MAX_LINKED_FILE_BYTES // 10 + 10))
    main = tmp_path / "main.pxl"
    main.write_text('SET a 1\nINCLUDE "big.pxl"\n')
    with pytest.raises(RuntimeError, match="MiB for one linked file"):
        Executor(registry, pipeline_path=main).run(parse(main.read_text(encoding="utf-8")))
