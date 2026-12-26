"""An unknown function in an expression is reported by the linter when no linker runs (editor, in memory)."""
from pixlang.commands import registry
from pixlang.linter import Linter, Severity
from pixlang.parser import parse


def lint(source, path=None):
    pipeline = parse('LOAD "a.png"\n' + source + 'SAVE "o.png"\n')
    return [d for d in Linter(registry).lint(pipeline, path=path) if d.code == "PX011"]


def test_unknown_function_in_set_is_an_error_at_the_call():
    (diag,) = lint("SET y nosuch(1)\n")
    assert diag.severity is Severity.ERROR
    assert diag.line == 2
    assert "Unknown function 'nosuch'" in diag.message


def test_it_suggests_the_closest_builtin():
    (diag,) = lint("SET y clam(1, 0, 5)\n")
    assert "Did you mean: clamp?" in diag.message


def test_unknown_function_in_a_command_argument_and_in_a_func_body():
    assert len(lint("BLUR (nosuch(3))\n")) == 1
    assert len(lint("FUNC F()\nSET y nosuch(1)\nENDFUNC\nF\n")) == 1


def test_builtins_user_funcs_and_imported_names_are_known():
    assert lint("SET y clamp(7, 0, 5)\n") == []
    assert lint("FUNC HALF(v)\nRETURN $v / 2\nENDFUNC\nSET y HALF(4)\n") == []
    assert lint("FROM \"lib.pxl\" IMPORT area\nSET y area(4)\n") == []


def test_a_call_through_a_module_alias_is_left_to_the_linker():
    assert lint("IMPORT \"lib.pxl\" AS L\nSET y L.area(4)\n") == []


def test_with_a_path_the_linker_reports_it_not_the_rule(tmp_path):
    assert lint("SET y nosuch(1)\n", path=tmp_path / "p.pxl") == []
