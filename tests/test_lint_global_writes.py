"""A variable a FUNC writes through GLOBAL exists for its caller, so reading it is not an error."""
from helpers import pxl_path

from pixlang.commands import registry
from pixlang.linter import Linter, Severity
from pixlang.parser import parse


def lint(source, path=None):
    found = Linter(registry).lint(parse('LOAD "a.png"\n' + source + 'SAVE "o.png"\n'), path=path)
    return [d for d in found if d.code == "PX005"]


def test_a_command_func_that_sets_a_global_defines_it_for_the_caller():
    source = "FUNC COUNT()\nGLOBAL total\nSET total 5\nENDFUNC\nCOUNT\nMEASURE n $total\n"
    assert lint(source) == []


def test_an_expression_func_that_sets_a_global_defines_it_for_the_caller():
    source = "FUNC f()\nGLOBAL t\nSET t 6\nRETURN 1\nENDFUNC\nSET q f()\nMEASURE m $t\n"
    assert lint(source) == []


def test_measure_through_global_counts():
    source = "FUNC COUNT()\nGLOBAL total\nMEASURE total 5\nENDFUNC\nCOUNT\nMEASURE n $total\n"
    assert lint(source) == []


def test_a_write_without_global_stays_local():
    source = "FUNC COUNT()\nSET total 5\nENDFUNC\nCOUNT\nMEASURE n $total\n"
    (diag,) = lint(source)
    assert diag.severity is Severity.ERROR and "$total" in diag.message


def test_a_write_on_one_path_only_is_a_warning():
    source = ("FUNC COUNT(a)\nGLOBAL total\nIF $a > 1\nSET total 5\nENDIF\nENDFUNC\n"
              "COUNT 2\nMEASURE n $total\n")
    (diag,) = lint(source)
    assert diag.severity is Severity.WARNING


def test_a_write_on_every_path_is_sure():
    source = ("FUNC COUNT(a)\nGLOBAL total\nIF $a > 1\nSET total 5\nELSE\nSET total 6\nENDIF\n"
              "ENDFUNC\nCOUNT 2\nMEASURE n $total\n")
    assert lint(source) == []


def test_the_global_declaration_applies_to_the_calls_of_nested_funcs():
    source = ("FUNC INNER()\nGLOBAL total\nSET total 5\nENDFUNC\n"
              "FUNC OUTER()\nINNER\nENDFUNC\nOUTER\nMEASURE n $total\n")
    assert lint(source) == []


def test_an_imported_func_that_sets_a_global_defines_it(tmp_path):
    (tmp_path / "lib.pxl").write_text(
        "EXPORT FUNC BUMP()\nGLOBAL hits\nSET hits 1\nENDFUNC\n", encoding="utf-8")
    main = tmp_path / "main.pxl"
    source = f'IMPORT "{pxl_path(tmp_path / "lib.pxl")}" AS lib\nlib.BUMP\nMEASURE n $hits\n'
    main.write_text(source, encoding="utf-8")
    assert lint(source, path=main) == []


def test_a_name_imported_with_from_defines_it_too(tmp_path):
    (tmp_path / "lib.pxl").write_text(
        "EXPORT FUNC BUMP()\nGLOBAL hits\nSET hits 1\nENDFUNC\n", encoding="utf-8")
    main = tmp_path / "main.pxl"
    source = f'FROM "{pxl_path(tmp_path / "lib.pxl")}" IMPORT BUMP\nBUMP\nMEASURE n $hits\n'
    main.write_text(source, encoding="utf-8")
    assert lint(source, path=main) == []
