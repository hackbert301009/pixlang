"""PX017 checks the arity of FUNC calls in expressions and of imported FUNCs, not only local statement calls."""
from pixlang.commands import registry
from pixlang.linter import Linter
from pixlang.parser import parse

AREA = "FUNC area(w, h=2)\n    RETURN $w * $h\nENDFUNC\n"
LIB = ("EXPORT FUNC GRID(cols, rows=4, extra=1)\n    GLOBAL cells\n    SET cells ($cols * $rows)\nENDFUNC\n"
       "EXPORT FUNC area(w, h=2)\n    RETURN $w * $h\nENDFUNC\n")


def px017(source):
    return [d for d in Linter(registry).lint(parse("ALLOC img 8 8 1 u8 1\nUSE img\n" + source))
            if d.code == "PX017"]


def px017_file(tmp_path, header, body):
    (tmp_path / "lib.pxl").write_text(LIB)
    main = tmp_path / "main.pxl"
    main.write_text("ALLOC img 8 8 1 u8 1\nUSE img\n" + header + body)
    return [d for d in Linter(registry).lint_file(main) if d.code == "PX017"]


def test_an_expression_call_with_too_few_arguments_is_reported():
    (diag,) = px017(AREA + "SET a area()\n")
    assert "area expects 1-2 argument(s), got 0 (missing 'w')" in diag.message
    assert diag.line == 6


def test_an_expression_call_with_too_many_arguments_is_reported():
    (diag,) = px017(AREA + "SET a area(1, 2, 3)\n")
    assert "area expects 1-2 argument(s), got 3" in diag.message


def test_expression_calls_nested_in_arguments_and_conditions_are_found():
    found = px017(AREA + "IF area() > 1\n    BLUR (area(1, 2, 3))\nENDIF\n")
    assert len(found) == 2


def test_calls_inside_a_func_body_are_checked_too():
    found = px017(AREA + "FUNC g(x)\n    RETURN area($x, 1, 2)\nENDFUNC\n")
    assert len(found) == 1


def test_valid_expression_calls_are_quiet():
    assert px017(AREA + "SET a area(3)\nSET b area(3, 4)\nSET c (area(1) + max(1, 2, 3))\n") == []


def test_builtin_functions_are_not_arity_checked_here():
    assert px017("SET a max(1, 2, 3, 4)\nSET b clamp(5, 0, 9)\n") == []


def test_a_command_func_with_a_module_prefix_is_checked(tmp_path):
    found = px017_file(tmp_path, 'IMPORT "lib.pxl" AS L\n', "L.GRID rows=1\n")
    assert len(found) == 1 and "missing required argument 'cols'" in found[0].message


def test_a_bare_imported_command_func_is_checked(tmp_path):
    found = px017_file(tmp_path, 'FROM "lib.pxl" IMPORT GRID\n', "GRID\nGRID 1 2 3 4\nGRID 2\nGRID 2 3 4\n")
    assert [d.line for d in found] == [4, 5]
    assert "GRID expects 1-3 argument(s), got 0 (missing 'cols')" in found[0].message
    assert "got 4" in found[1].message


def test_an_imported_expression_func_is_checked(tmp_path):
    found = px017_file(tmp_path, 'IMPORT "lib.pxl" AS L\nFROM "lib.pxl" IMPORT area\n',
                       "SET a L.area(1, 2, 3)\nSET b area()\nSET c area(2)\nSET d L.area(2, 3)\n")
    assert [d.line for d in found] == [5, 6]
    assert "area expects 1-2" in found[0].message


def test_imported_calls_within_the_arity_are_quiet(tmp_path):
    body = "L.GRID 3\nL.GRID cols=2 rows=3\nSET a L.area(2)\n"
    assert px017_file(tmp_path, 'IMPORT "lib.pxl" AS L\n', body) == []


def test_a_call_to_an_imported_func_is_not_reported_twice(tmp_path):
    found = px017_file(tmp_path, 'FROM "lib.pxl" IMPORT GRID\n', "GRID\n")
    assert len(found) == 1
