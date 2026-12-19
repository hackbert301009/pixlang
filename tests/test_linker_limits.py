"""A tree of thousands of IMPORTs must stop at a limit, not burn minutes of CPU."""
from pixlang.linker import MAX_IMPORTS_PER_UNIT, MAX_LINKED_UNITS, Linker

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
