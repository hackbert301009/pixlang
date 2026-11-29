"""FRAME: how the origin moves positions, who inherits it and how it is left."""
import random

import pytest

from pixlang.commands import registry
from pixlang.commands.registry import CommandRegistry
from pixlang.executor import Executor
from pixlang.parser import PixAssertionError, PixRuntimeError, parse


def make_registry():
    """A registry with commands that record the positions they receive."""
    local = CommandRegistry()
    seen = []

    @local.register("PROBE", points=(("x", "y"),))
    def cmd_probe(image, x: float, y: float, ex: float = 0.0, ey: float = 0.0):
        seen.append((x, y, ex, ey))
        return image

    @local.register("WHOLE", points=(("x", "y"),))
    def cmd_whole(image, x: int, y: int):
        seen.append((x, y))
        return image

    @local.register("SIZED", points=(("x", "y"),))
    def cmd_sized(image, x: int, y: int, w: int, h: int):
        seen.append((x, y, w, h))
        return image

    @local.register("UNDECLARED")
    def cmd_undeclared(image, x: int, y: int):
        seen.append((x, y))
        return image

    @local.register("NOTHING", points=())
    def cmd_nothing(image, x: int, y: int):
        seen.append((x, y))
        return image

    @local.register("SLIDE", points=(("x", None),))
    def cmd_slide(image, x: int, y: int):
        seen.append((x, y))
        return image

    return local, seen


def run(source):
    local, seen = make_registry()
    ex = Executor(registry=local)
    ex.run(parse(source))
    return ex, seen


def error_of(source):
    local, _ = make_registry()
    ex = Executor(registry=local)
    with pytest.raises((PixRuntimeError, PixAssertionError)) as err:
        ex.run(parse(source))
    return err.value, ex


def test_a_position_moves_by_the_origin_and_outside_it_does_not():
    _, seen = run("WHOLE 1 2\nFRAME 10 20\n  WHOLE 1 2\nEND\nWHOLE 1 2")
    assert seen == [(1, 2), (11, 22), (1, 2)]


def test_sizes_are_not_moved():
    _, seen = run("FRAME 100 200\n  SIZED 1 2 30 40\nEND")
    assert seen == [(101, 202, 30, 40)]


def test_nested_frames_add_up():
    _, seen = run("FRAME 10 20\n  FRAME 1 2\n    WHOLE 0 0\n  END\n  WHOLE 0 0\nEND")
    assert seen == [(11, 22), (10, 20)]


def test_origin_is_an_expression_over_variables():
    _, seen = run("SET ox 30\nFRAME $ox ($ox * 2)\n  WHOLE 1 1\nEND")
    assert seen == [(31, 61)]


def test_origin_is_read_when_the_block_starts():
    _, seen = run("SET ox 5\nFRAME $ox 0\n  SET ox 100\n  WHOLE 0 0\nEND")
    assert seen == [(5, 0)]


def test_positions_given_by_name_move_too():
    _, seen = run("FRAME 10 20\n  SIZED y=1 x=2 h=4 w=3\nEND")
    assert seen == [(12, 21, 3, 4)]


def test_a_variable_position_moves_by_value():
    _, seen = run("SET px 7\nFRAME 10 0\n  WHOLE $px 0\nEND")
    assert seen == [(17, 0)]


def test_whole_number_parameters_use_the_origin_rounded_to_a_pixel():
    _, seen = run("FRAME 100.4 200.5\n  WHOLE 0 0\nEND")
    assert seen == [(100, 201)]


def test_float_parameters_use_the_exact_origin():
    _, seen = run("FRAME 0.25 0.5\n  PROBE 1 1\nEND")
    assert seen == [(1.25, 1.5, 0.0, 0.0)]


def test_a_command_may_declare_one_axis():
    _, seen = run("FRAME 10 20\n  SLIDE 1 2\nEND")
    assert seen == [(11, 2)]


def test_a_command_declaring_no_positions_is_left_alone_inside_a_frame():
    _, seen = run("FRAME 10 20\n  NOTHING 1 2\nEND")
    assert seen == [(1, 2)]


def test_a_command_that_forgot_to_declare_is_refused_inside_a_frame():
    err, _ = error_of("FRAME 10 20\n  UNDECLARED 1 2\nEND")
    assert err.line == 2
    assert "[UNDECLARED] parameter 'x' looks like a position but the command does not declare it" in str(err)


def test_a_frame_at_the_origin_refuses_it_too_so_the_mistake_does_not_wait_for_a_shift():
    err, _ = error_of("FRAME 0 0\n  UNDECLARED 1 2\nEND")
    assert "[UNDECLARED]" in str(err)


def test_a_command_that_forgot_to_declare_runs_outside_a_frame_and_inside_a_roi():
    _, seen = run("ALLOC img 20 20 1 u8 0\nUSE img\nUNDECLARED 1 2\nFRAME 5 5\n  ROI 0 0 9 9\n"
                  "    UNDECLARED 3 4\n  ROI_RESET\nEND")
    assert seen == [(1, 2), (3, 4)]


def test_frame_stops_applying_inside_a_roi_whose_crop_has_its_own_coordinates():
    _, seen = run("ALLOC img 100 100 1 u8 0\nUSE img\nFRAME 10 20\n  ROI 0 0 50 50\n"
                  "    WHOLE 1 1\n    FRAME 3 4\n      WHOLE 1 1\n    END\n  ROI_RESET\n  WHOLE 1 1\nEND")
    assert seen == [(1, 1), (4, 5), (11, 21)]


def test_roi_inside_a_frame_pastes_the_result_where_it_was_cut():
    source = "ALLOC img 40 40 1 u8 0\nUSE img\nFRAME 10 20\n  ROI 2 3 5 4\n    INVERT\n  ROI_RESET\nEND"
    ex = Executor(registry=registry)
    ex.run(parse(source))
    image = ex.image["_image"] if isinstance(ex.image, dict) else ex.image
    rows, cols = (image != 0).nonzero()
    assert (rows.min(), rows.max(), cols.min(), cols.max()) == (23, 26, 12, 16)


def test_func_called_inside_a_frame_inherits_it():
    _, seen = run("FUNC AT_ORIGIN()\n  WHOLE 0 0\nENDFUNC\nAT_ORIGIN\nFRAME 10 20\n  AT_ORIGIN\nEND")
    assert seen == [(0, 0), (10, 20)]


def test_a_frame_inside_a_func_ends_with_the_call():
    _, seen = run("FUNC SHIFTED()\n  FRAME 5 5\n    WHOLE 0 0\n  END\nENDFUNC\nSHIFTED\nWHOLE 0 0")
    assert seen == [(5, 5), (0, 0)]


def test_buffer_indexing_is_not_shifted():
    ex, _ = run("ALLOC b 4 4 1 u8 0\nFRAME 2 2\n  SET b[0, 0] 9\n  SET v b[0, 0]\nEND")
    assert ex.context["vars"]["v"] == 9


def test_variables_set_inside_keep_their_values_after():
    ex, _ = run("FRAME 2 2\n  SET inside 1\nEND\nSET after $inside + 1")
    assert ex.context["vars"]["after"] == 2


@pytest.mark.parametrize("origin", ["(1e999 - 1e999)", "(1e999 * 10)", '"a"', "true"])
def test_origin_must_be_finite_numbers(origin):
    err, _ = error_of(f"FRAME {origin} 0\nEND")
    assert "[FRAME] the origin must be two finite numbers" in str(err)
    assert err.line == 1


def test_a_missing_template_gives_the_frame_origin_minus_one():
    _, seen = run("SET tpl_x -1\nSET tpl_y -1\nFRAME $tpl_x $tpl_y\n  WHOLE 5 5\nEND")
    assert seen == [(4, 4)]


def test_frame_stack_is_visible_while_running_and_empty_after():
    local, _ = make_registry()
    stacks = []

    @local.register("WATCH")
    def cmd_watch(image):
        stacks.append([(o.kind, o.x, o.y, o.line) for o in executor.origins.entries])
        return image

    executor = Executor(registry=local)
    executor.run(parse("FRAME 1 2\n  FRAME 3 4\n    WATCH\n  END\nEND"))
    assert stacks == [[("frame", 1, 2, 1), ("frame", 4, 6, 2)]]
    assert executor.origins.entries == ()


def test_roi_and_with_appear_in_the_stack_as_regions():
    local, _ = make_registry()
    stacks = []

    @local.register("WATCH")
    def cmd_watch(image):
        stacks.append([(o.kind, o.x, o.y) for o in executor.origins.entries])
        return image

    executor = Executor(registry=local)
    executor.run(parse("ALLOC img 20 20 1 u8 0\nUSE img\nFRAME 1 2\n  ROI 0 0 10 10\n    WATCH\n"
                       "  ROI_RESET\nEND"))
    assert stacks == [[("frame", 1, 2), ("region", 0, 0)]]


def test_an_error_inside_a_frame_leaves_no_origin_behind():
    err, ex = error_of("FRAME 5 5\n  FRAME 1 1\n    ASSERT 1 == 2\n  END\nEND")
    assert isinstance(err, PixAssertionError)
    assert ex.origins.entries == ()


def test_a_command_error_inside_a_frame_leaves_no_origin_behind():
    _, ex = error_of("FRAME 5 5\n  WHOLE 1\nEND")
    assert ex.origins.entries == ()


def test_a_second_run_starts_without_origin():
    local, seen = make_registry()
    ex = Executor(registry=local)
    with pytest.raises(PixAssertionError):
        ex.run(parse("FRAME 5 5\n  ASSERT 1 == 2\nEND"))
    ex.run(parse("WHOLE 0 0"))
    assert seen == [(0, 0)]


@pytest.mark.parametrize("leave", ["BREAK", "CONTINUE"])
def test_leaving_a_frame_with_a_loop_jump_restores_the_origin(leave):
    _, seen = run(f"REPEAT 2\n  WHOLE 0 0\n  FRAME 10 10\n    {leave}\n  END\nEND\nWHOLE 0 0")
    expected = [(0, 0), (0, 0)] if leave == "CONTINUE" else [(0, 0)]
    assert seen == expected + [(0, 0)]


def test_return_from_inside_nested_frames_restores_the_origin():
    source = ("FUNC LEAVE()\n  FRAME 3 3\n    FRAME 4 4\n      RETURN\n    END\n  END\nENDFUNC\n"
              "FRAME 100 100\n  LEAVE\n  WHOLE 0 0\nEND\nWHOLE 0 0")
    _, seen = run(source)
    assert seen == [(100, 100), (0, 0)]


class Generator:
    """Random programs whose every probe knows the offset it must see."""

    def __init__(self, seed):
        self.rng = random.Random(seed)
        self.depth_limit = 4

    def block(self, depth, base, in_loop, in_func):
        lines = []
        for _ in range(self.rng.randint(1, 4)):
            lines += self.statement(depth, base, in_loop, in_func)
        return lines

    def probe(self, base):
        return [f"PROBE 0 0 ({base[0]}) ({base[1]})"]

    def statement(self, depth, base, in_loop, in_func):
        choices = ["probe", "probe"]
        if depth < self.depth_limit:
            choices += ["frame", "frame", "loop", "if"]
            if not in_func:
                choices.append("call")
        if in_loop:
            choices += ["break", "continue"]
        if in_func:
            choices += ["return"]
        pick = self.rng.choice(choices)
        if pick == "probe":
            return self.probe(base)
        if pick == "frame":
            dx, dy = self.rng.randint(-5, 9), self.rng.randint(-5, 9)
            inner = (f"{base[0]} + {dx}", f"{base[1]} + {dy}")
            body = self.block(depth + 1, inner, in_loop, in_func)
            return [f"FRAME {dx} {dy}"] + ["  " + ln for ln in body] + ["END"]
        if pick == "loop":
            body = self.block(depth + 1, base, True, in_func)
            return ["REPEAT 3"] + ["  " + ln for ln in body] + ["END"]
        if pick == "if":
            body = self.block(depth + 1, base, in_loop, in_func)
            return ["IF 1 == 1"] + ["  " + ln for ln in body] + ["ENDIF"]
        if pick == "call":
            return [f"INNER ({base[0]}) ({base[1]})"]
        return [pick.upper()]


@pytest.mark.parametrize("seed", range(40))
def test_every_probe_sees_exactly_the_frames_around_it(seed):
    gen = Generator(seed)
    inner = gen.block(1, ("$ex", "$ey"), False, True)
    outer = gen.block(0, ("0", "0"), False, False)
    source = "\n".join(
        ["FUNC INNER(ex, ey)"] + ["  " + ln for ln in inner] + ["ENDFUNC"] + outer
        + ["PROBE 0 0 0 0"])
    ex, seen = run(source)
    for x, y, expected_x, expected_y in seen:
        assert (x, y) == (expected_x, expected_y), source
    assert seen[-1] == (0, 0, 0, 0)
    assert ex.origins.entries == ()
