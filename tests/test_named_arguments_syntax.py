"""Named arguments in command calls: how `name=value` is read."""
import pytest

from pixlang.parser import PixSyntaxError, parse
from pixlang.parser.ast_nodes import BareIdent, Binary, VarRef


def only_command(source):
    (cmd,) = parse(source).commands
    return cmd


def test_named_arguments_follow_the_positional_ones():
    cmd = only_command("CALIPER 20 50 160 1 polarity=dark_to_bright min_edges=0")
    assert cmd.args == [20, 50, 160, 1]
    assert list(cmd.named) == ["polarity", "min_edges"]
    assert cmd.named["polarity"] == BareIdent(name="dark_to_bright", line=1, col=30)
    assert cmd.named["min_edges"] == 0


def test_command_without_names_has_an_empty_mapping():
    cmd = only_command("THRESHOLD 120 inv")
    assert cmd.named == {}
    assert cmd.name_locs == {}


def test_names_only():
    cmd = only_command("IN_RANGE l1=40 l2=80 l3=80 h1=85 h2=255 h3=255")
    assert cmd.args == []
    assert cmd.named == {"l1": 40, "l2": 80, "l3": 80, "h1": 85, "h2": 255, "h3": 255}


def test_each_name_remembers_its_position_for_error_carets():
    cmd = only_command("THRESHOLD 120 mode=inv")
    assert cmd.name_locs == {"mode": (1, 15)}


@pytest.mark.parametrize("text,check", [
    ("RESIZE width=$w height=480", lambda n: n["width"] == VarRef(var_name="w", line=1, col=14)),
    ("RESIZE width=($w / 2) height=480", lambda n: isinstance(n["width"], Binary)),
    ("RESIZE width=-5 height=2", lambda n: n["width"] == -5),
    ('SAVE path="out.png"', lambda n: n["path"] == "out.png"),
    ("ROTATE 3 mode=true", lambda n: n["mode"] is True),
])
def test_values_are_the_expressions_positional_arguments_take(text, check):
    assert check(only_command(text).named)


def test_continuation_lines_may_carry_named_arguments():
    cmd = only_command("CALIPER 20 50 160 1 \\\n    polarity=dark_to_bright \\\n    min_edges=0")
    assert list(cmd.named) == ["polarity", "min_edges"]
    assert cmd.name_locs["min_edges"] == (3, 5)


def test_comparison_operators_are_not_named_arguments():
    with pytest.raises(PixSyntaxError, match="in command arguments"):
        parse("THRESHOLD x==3")
    with pytest.raises(PixSyntaxError, match="in command arguments"):
        parse("THRESHOLD x<=3")


def test_set_and_measure_keep_their_equals_forms():
    program = parse("SET x = 5\nSET y=6\nMEASURE width ($x + 1) px\nFOR i = 1 TO 2\nEND")
    assert [type(s).__name__ for s in program.commands] == [
        "SetVar", "SetVar", "MeasureStmt", "ForBlock"]


def test_pointer_assignment_is_untouched():
    program = parse("ALLOC b 4 4\nSET p &b[0, 0]\n*p = 7")
    assert type(program.commands[-1]).__name__ == "SetVar"


def test_positional_after_named_is_an_error_at_the_positional():
    with pytest.raises(PixSyntaxError) as err:
        parse("THRESHOLD mode=inv 120")
    assert (err.value.line, err.value.col) == (1, 20)
    assert "positional argument after named argument 'mode'" in err.value.msg


def test_repeating_a_name_is_an_error_at_the_second_use():
    with pytest.raises(PixSyntaxError) as err:
        parse("CALIPER 1 2 3 4 min_edges=0 min_edges=1")
    assert (err.value.line, err.value.col) == (1, 29)
    assert "'min_edges' is given twice" in err.value.msg


def test_name_without_value():
    with pytest.raises(PixSyntaxError, match="needs a value"):
        parse("THRESHOLD 120 mode=")


@pytest.mark.parametrize("text", ["THRESHOLD 120 mode = inv", "THRESHOLD 120 mode= inv",
                                  "THRESHOLD 120 mode =inv"])
def test_spaces_around_the_equals_sign_are_explained(text):
    with pytest.raises(PixSyntaxError, match=r"write it as name=value"):
        parse(text)


def test_all_caps_name_is_not_a_parameter():
    with pytest.raises(PixSyntaxError):
        parse("THRESHOLD 120 MODE=inv")
