"""FUNC parameters with defaults: parsing, calling, linking and linting."""
import pytest
from hypothesis import given
from hypothesis import strategies as st
from strategies import ast_shape, property_settings

from pixlang.commands import registry
from pixlang.executor import Executor
from pixlang.linter import Linter, Severity
from pixlang.parser import PixRuntimeError, PixSyntaxError, parse, parse_expression
from pixlang.parser.ast_nodes import FuncDef, expr_source

GRID = """\
FUNC GRID(cols, rows=4)
    SET cells ($cols * $rows)
ENDFUNC
"""
PRELUDE = "ALLOC img 30 20 1 u8 100\nUSE img\n"


def run(source):
    ex = Executor(registry=registry)
    ex.run(parse(PRELUDE + source))
    return ex


def error_of(source):
    with pytest.raises(PixRuntimeError) as err:
        run(source)
    return str(err.value)


def lint(source):
    return Linter(registry).lint(parse(PRELUDE + source))


def px017(source):
    return [d for d in lint(source) if d.code == "PX017"]


def definition(source):
    return next(s for s in parse(source).body if isinstance(s, FuncDef))


def test_defaults_are_kept_next_to_the_parameter_names():
    fn = definition(GRID)
    assert fn.params == ["cols", "rows"]
    assert list(fn.defaults) == ["rows"]
    assert expr_source(fn.defaults["rows"]) == "4"


def test_default_can_be_arithmetic_of_literals_and_strings():
    fn = definition('FUNC f(a, b=2 * 3 + 1, c="x", d=-1.5, e=true)\nRETURN 1\nENDFUNC\n')
    assert [expr_source(fn.defaults[k]) for k in "bcde"] == ["((2 * 3) + 1)", '"x"', "-1.5", "true"]


def test_a_function_call_uses_the_default_for_a_missing_argument():
    source = "FUNC area(w, h=4)\nRETURN $w * $h\nENDFUNC\nSET a area(3)\nSET b area(3, 5)\n"
    assert run(source).context["vars"]["a"] == 12
    assert run(source).context["vars"]["b"] == 15


def test_default_arithmetic_is_evaluated_at_the_call():
    source = "FUNC f(a, b=2 * 3 + 1)\nRETURN $a + $b\nENDFUNC\nSET r f(1)\n"
    assert run(source).context["vars"]["r"] == 8


def test_command_function_with_positional_and_named_calls():
    body = GRID.replace("SET cells", "GLOBAL cells\n    SET cells")
    for call, cells in [("GRID 3", 12), ("GRID 3 5", 15), ("GRID cols=2", 8),
                        ("GRID 2 rows=6", 12), ("GRID rows=2 cols=3", 6)]:
        assert run(body + call + "\n").context["vars"]["cells"] == cells, call


def test_a_default_in_the_middle_is_filled_when_a_later_one_is_named():
    source = ("FUNC F(a, b=2, c=3)\nGLOBAL out\nSET out ($a * 100 + $b * 10 + $c)\nENDFUNC\n"
              "F 1 c=9\n")
    assert run(source).context["vars"]["out"] == 129


def test_missing_required_argument_is_named():
    assert "missing 'cols'" in error_of(GRID + "SET n 1\nGRID\n")
    message = error_of("FUNC f(a, b, c=1)\nRETURN 1\nENDFUNC\nSET r f(1)\n")
    assert "takes 2 to 3 arguments (a, b, c=1), got 1" in message and "missing 'b'" in message


def test_missing_required_argument_by_name_is_named():
    assert "missing required argument 'cols'" in error_of(GRID + "GRID rows=2\n")


def test_too_many_arguments_still_fail():
    assert "takes 1 to 2 arguments (cols, rows=4), got 3" in error_of(GRID + "GRID 1 2 3\n")


def test_functions_without_defaults_keep_their_message():
    message = error_of("FUNC f(a, b)\nRETURN 1\nENDFUNC\nSET r f(1)\n")
    assert "takes 2 arguments (a, b), got 1" in message


@pytest.mark.parametrize("header,message", [
    ("FUNC f(a=1, b)", "parameter 'b' needs a default because 'a' has one"),
    ("FUNC f(a, b=$x)", "default of 'b' must be a constant"),
    ("FUNC f(a, b=g(1))", "default of 'b' must be a constant"),
    ("FUNC f(a, b=c)", "default of 'b' must be a constant"),
    ("FUNC f(a, b=)", "expected a value"),
    ("FUNC f(a, b=2**3)", r"default of 'b' must be a constant: .*not '\*3'"),
    ("FUNC f(a, b=*a)", r"default of 'b' must be a constant: .*not '\*a'"),
    ("FUNC f(a, b=&5)", r"default of 'b' must be a constant: .*not '&5'"),
    ("FUNC f(a, b=&buf[0])", r"default of 'b' must be a constant: .*not '&buf\[0\]'"),
    ("FUNC f(a,)", "trailing comma in the parameter list of f"),
    ("FUNC f(a=1,)", "trailing comma in the parameter list of f"),
    ("FUNC f(,a)", "a parameter name"),
    ("FUNC f(a, a=1)", "duplicate parameter 'a'"),
])
def test_bad_defaults_are_syntax_errors(header, message):
    with pytest.raises(PixSyntaxError, match=message):
        parse(f"{header}\nRETURN 1\nENDFUNC\n")


def test_linter_accepts_calls_within_the_arity():
    for call in ("GRID 2", "GRID 2 3", "GRID cols=2", "GRID 2 rows=3", "GRID rows=3 cols=2"):
        assert px017(GRID + call + "\n") == [], call


def test_linter_names_the_missing_parameter():
    (diag,) = px017(GRID + "GRID\n")
    assert diag.severity is Severity.ERROR
    assert "GRID expects 1-2 argument(s), got 0" in diag.message and "missing 'cols'" in diag.message
    assert "Usage: GRID <cols> [rows=4]" in diag.message
    (named,) = px017(GRID + "GRID rows=2\n")
    assert "missing required argument 'cols'" in named.message


def test_linter_rejects_too_many_arguments():
    (diag,) = px017(GRID + "GRID 1 2 3\n")
    assert "expects 1-2 argument(s), got 3" in diag.message


def test_parameters_with_defaults_are_defined_inside_the_body():
    found = lint("FUNC f(a, b=1)\nSET c ($a + $b)\nENDFUNC\n")
    assert [d for d in found if d.code in ("PX005", "PX004")] == []


def test_exported_default_function_works_across_an_import(tmp_path):
    from pixlang.linker import Linker
    lib = tmp_path / "lib.pxl"
    lib.write_text("EXPORT FUNC scale(v, k=3)\nRETURN $v * $k\nENDFUNC\n")
    main = tmp_path / "main.pxl"
    main.write_text('FROM "lib.pxl" IMPORT scale\nSET a scale(2)\nSET b scale(2, 5)\n')
    program = Linker().link(main)
    ex = Executor(registry=registry)
    ex.run(program)
    assert (ex.context["vars"]["a"], ex.context["vars"]["b"]) == (6, 10)


CONSTANT_SOURCE = st.recursive(
    st.one_of(st.integers(0, 99).map(str), st.sampled_from(["1.5", "true", '"s"', "0x10"])),
    lambda sub: st.one_of(
        st.builds("{} {} {}".format, sub, st.sampled_from(["+", "-", "*", "<", "and"]), sub),
        st.builds("-{}".format, sub), st.builds("({})".format, sub)),
    max_leaves=6)


@property_settings(100)
@given(st.lists(CONSTANT_SOURCE, min_size=1, max_size=3))
def test_defaults_survive_printing_and_parsing_again(sources):
    names = [f"p{i}" for i in range(len(sources))]
    header = ", ".join(["a"] + [f"{n}={s}" for n, s in zip(names, sources)])
    fn = definition(f"FUNC f({header})\nRETURN 1\nENDFUNC\n")
    printed = ", ".join(["a"] + [f"{n}={expr_source(fn.defaults[n])}" for n in names])
    again = definition(f"FUNC f({printed})\nRETURN 1\nENDFUNC\n")
    assert fn.params == again.params
    for n in names:
        assert ast_shape(fn.defaults[n]) == ast_shape(again.defaults[n])
        assert ast_shape(parse_expression(expr_source(fn.defaults[n]))) == ast_shape(fn.defaults[n])


def test_a_default_that_cannot_be_computed_is_reported_at_the_func_line_before_any_call():
    source = "SET x 1\nFUNC f(a, b=1/0)\n    RETURN $a\nENDFUNC\nSET y 2\n"
    with pytest.raises(PixRuntimeError) as err:
        Executor(registry=registry).run(parse(source))
    assert err.value.line == 2
    assert err.value.msg == "default for parameter b of f: division by zero"


def test_a_default_error_is_the_same_when_the_function_is_called():
    source = "FUNC f(a, b=1/0)\n    RETURN $a\nENDFUNC\nSET r f(1)\n"
    with pytest.raises(PixRuntimeError) as err:
        Executor(registry=registry).run(parse(source))
    assert err.value.line == 1 and "default for parameter b of f: division by zero" in err.value.msg


def test_defaults_that_compute_fine_are_still_evaluated_for_each_call():
    source = "FUNC f(a, b=2 * 3)\n    RETURN $a + $b\nENDFUNC\nSET r f(1)\nSET s f(1, 10)\n"
    ex = run(source)
    assert (ex.context["vars"]["r"], ex.context["vars"]["s"]) == (7, 11)
