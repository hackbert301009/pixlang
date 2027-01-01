"""A FUNC that reads a global which is only SET after the call fails at run time; the linter says so."""
from pixlang.commands import registry
from pixlang.linter import Linter, Severity
from pixlang.parser import parse

FUNC = "FUNC SHOW()\nSET y $k + 1\nENDFUNC\n"


def lint(source):
    found = Linter(registry).lint(parse('LOAD "a.png"\n' + source + 'SAVE "o.png"\n'))
    return [d for d in found if d.code == "PX022"]


def test_call_before_the_first_set_of_a_global_the_body_reads_is_a_warning():
    (diag,) = lint(FUNC + "SHOW\nSET k 3\n")
    assert diag.severity is Severity.WARNING
    assert diag.line == 5
    assert "SHOW" in diag.message and "$k" in diag.message and "line 3" in diag.message


def test_call_in_an_expression_counts():
    (diag,) = lint("FUNC GET()\nRETURN $k\nENDFUNC\nSET v GET()\nSET k 3\n")
    assert diag.line == 5


def test_call_after_the_set_is_fine():
    assert lint(FUNC + "SET k 3\nSHOW\n") == []


def test_a_parameter_or_a_local_of_the_same_name_is_not_a_global():
    assert lint("FUNC SHOW(k)\nSET y $k\nENDFUNC\nSHOW 1\nSET k 3\n") == []
    assert lint("FUNC SHOW()\nSET k 1\nSET y $k\nENDFUNC\nSHOW\nSET k 3\n") == []


def test_the_read_may_be_in_a_FUNC_the_body_calls():
    (diag,) = lint(FUNC + "FUNC OUTER()\nSHOW\nENDFUNC\nOUTER\nSET k 3\n")
    assert diag.line == 8 and "$k" in diag.message


def test_a_definition_that_may_come_first_means_unsure_so_no_warning():
    assert lint(FUNC + "SET n 1\nIF $n > 0\nSET k 2\nENDIF\nSHOW\nSET k 3\n") == []
    assert lint(FUNC + "REPEAT 2\nSHOW\nSET k 3\nEND\n") == []
    assert lint(FUNC + "IF 1\nSHOW\nENDIF\nSET k 3\n") == []


def test_a_variable_given_on_the_command_line_is_defined():
    pipeline = parse('LOAD "a.png"\n' + FUNC + 'SHOW\nSET k 3\nSAVE "o.png"\n')
    found = Linter(registry, config_vars={"k"}).lint(pipeline)
    assert [d for d in found if d.code == "PX022"] == []


def test_a_call_that_comes_after_a_func_that_defined_it_is_fine():
    src = ("FUNC MK()\nMEASURE k 1\nENDFUNC\n" + FUNC + "SHOW\nSET k 3\n")
    assert [d.line for d in lint(src)] == [8]


def test_a_call_whose_own_statement_is_the_only_definition_is_reported():
    (diag,) = lint("FUNC GET()\nRETURN $g\nENDFUNC\nSET g GET()\n")
    assert diag.line == 5 and "$g" in diag.message


def test_a_measure_of_the_call_is_the_only_definition_too():
    (diag,) = lint("FUNC GET()\nRETURN $g\nENDFUNC\nMEASURE g GET()\n")
    assert diag.line == 5


def test_an_earlier_definition_still_silences_the_own_statement_case():
    assert lint("SET g 1\nFUNC GET()\nRETURN $g\nENDFUNC\nSET g GET()\n") == []
