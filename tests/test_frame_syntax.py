"""FRAME blocks: how they are read."""
import pytest

from pixlang.parser import PixSyntaxError, parse
from pixlang.parser.ast_nodes import FrameBlock, RoiBlock, VarRef, walk_statements


def only(source):
    (stmt,) = parse(source).commands
    return stmt


def test_frame_holds_an_origin_and_a_body():
    frame = only("FRAME 10 20\n  BLUR 3\n  ROI 1 2 3 4\n    BLUR 5\n  ROI_RESET\nEND")
    assert isinstance(frame, FrameBlock)
    assert (frame.x, frame.y) == (10, 20)
    assert [type(s).__name__ for s in frame.body] == ["Command", "RoiBlock"]


def test_origin_takes_the_same_expressions_as_command_arguments():
    frame = only("FRAME $tpl_x ($tpl_y + 5)\nEND")
    assert frame.x == VarRef(var_name="tpl_x", line=1, col=7)
    assert frame.y.op == "+"


def test_frames_nest():
    outer = only("FRAME 1 2\n  FRAME 3 4\n    BLUR 3\n  END\nEND")
    (inner,) = outer.body
    assert isinstance(inner, FrameBlock) and (inner.x, inner.y) == (3, 4)


def test_empty_body_is_fine():
    assert only("FRAME 0 0\nEND").body == []


def test_walk_statements_visits_the_body():
    program = parse("FRAME 0 0\n  BLUR 3\nEND")
    assert [type(s).__name__ for s in walk_statements(program.commands)] == ["FrameBlock", "Command"]


def test_break_and_continue_pass_through_a_frame_inside_a_loop():
    program = parse("REPEAT 2\n  FRAME 0 0\n    BREAK\n  END\nEND")
    assert isinstance(program.commands[0].body[0], FrameBlock)


def test_frame_inside_a_func():
    program = parse("FUNC SHIFTED(x)\n  FRAME $x 0\n    RETURN\n  END\nENDFUNC")
    assert isinstance(program.commands[0].body[0], FrameBlock)


def test_a_roi_block_inside_keeps_its_own_closer():
    frame = only("FRAME 1 1\n  ROI 0 0 2 2\n  ROI_RESET\nEND")
    assert isinstance(frame.body[0], RoiBlock)


def test_without_an_angle_the_frame_is_not_rotated():
    assert only("FRAME 1 2\nEND").angle == 0


def test_the_angle_is_a_named_argument_taking_an_expression():
    frame = only("FRAME 10 20 angle=30\n  BLUR 3\nEND")
    assert (frame.x, frame.y, frame.angle) == (10, 20, 30)
    computed = only("FRAME $cx $cy angle=($rect_angle + 90)\nEND")
    assert computed.angle.op == "+"
    assert only("FRAME 1 2 angle=$rect_angle\nEND").angle == VarRef(var_name="rect_angle", line=1, col=17)


def test_a_third_positional_value_asks_for_the_name():
    with pytest.raises(PixSyntaxError) as err:
        parse("FRAME 1 2 30\nEND")
    assert (err.value.line, err.value.col) == (1, 11)
    assert "FRAME x y angle=30" in err.value.msg


@pytest.mark.parametrize("source,message", [
    ("FRAME 1 2 turn=30\nEND", "FRAME takes only the named argument angle"),
    ("FRAME 1 2 angle=1 angle=2\nEND", "argument 'angle' is given twice"),
    ("FRAME 1 2 angle=\nEND", "argument 'angle=' needs a value"),
    ("FRAME 1 2 angle = 30\nEND", "without spaces around '='"),
    ("FRAME 1 2 angle=30 40\nEND", "FRAME x y angle=30"),
    ("FRAME angle=30\nEND", "FRAME does not take names for the origin; write FRAME x y angle=30"),
])
def test_bad_angle_arguments_are_explained(source, message):
    with pytest.raises(PixSyntaxError, match=message):
        parse(source)


@pytest.mark.parametrize("source", ["FRAME\nEND", "FRAME 5\nEND"])
def test_origin_needs_both_coordinates(source):
    with pytest.raises(PixSyntaxError, match="FRAME needs an origin: FRAME x y"):
        parse(source)


def test_missing_end_names_the_opening_line():
    with pytest.raises(PixSyntaxError, match=r"unterminated FRAME block opened at line 2 \(expected END\)"):
        parse("BLUR 3\nFRAME 1 2\n  BLUR 3\n")


def test_wrong_closer_is_explained():
    with pytest.raises(PixSyntaxError, match="expected END to close FRAME from line 1, found ROI_RESET"):
        parse("FRAME 1 2\nROI_RESET")


def test_stray_end_message_names_frame():
    with pytest.raises(PixSyntaxError, match="END without REPEAT, WHILE, FOR, WITH or FRAME"):
        parse("END")


def test_text_after_the_origin_is_an_error():
    with pytest.raises(PixSyntaxError):
        parse("FRAME 1 2 BLUR\nEND")


def test_function_definitions_are_not_allowed_inside():
    with pytest.raises(PixSyntaxError, match="only allowed at the top level"):
        parse("FRAME 0 0\n  FUNC F()\n  ENDFUNC\nEND")
