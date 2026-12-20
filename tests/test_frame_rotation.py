"""FRAME x y angle=a: positions inside the block are turned about the origin."""
import math

import pytest

from pixlang.commands.registry import CommandRegistry
from pixlang.executor import Executor
from pixlang.parser import PixRuntimeError, parse


def make_registry():
    """Commands that record the positions they receive, one for each way of following a rotation."""
    local = CommandRegistry()
    seen = []

    @local.register("PROBE", points=(("x", "y"),), rotation="points")
    def cmd_probe(image, x: float, y: float):
        seen.append((x, y))
        return image

    @local.register("WHOLE", points=(("x", "y"),), rotation="points")
    def cmd_whole(image, x: int, y: int):
        seen.append((x, y))
        return image

    @local.register("SEGMENT", points=(("x1", "y1"), ("x2", "y2")), rotation="points")
    def cmd_segment(image, x1: float, y1: float, x2: float, y2: float):
        seen.append((x1, y1, x2, y2))
        return image

    @local.register("MAYBE", points=(("x", "y"),), rotation="points")
    def cmd_maybe(image, x: float = None, y: float = None):
        seen.append((x, y))
        return image

    @local.register("SIZED", points=(("x", "y"),))
    def cmd_sized(image, x: int, y: int, w: int, h: int):
        seen.append((x, y, w, h))
        return image

    @local.register("SLIDE", points=(("x", None),), rotation="points")
    def cmd_slide(image, x: int, y: int):
        seen.append((x, y))
        return image

    @local.register("NOTHING", points=())
    def cmd_nothing(image, x: int, y: int):
        seen.append((x, y))
        return image

    @local.register("FRAMED", points=(("x", "y"),), rotation="frame")
    def cmd_framed(image, x: int, y: int, _ctx: dict = None):
        frame = _ctx.get("frame")
        seen.append((x, y, None if frame is None else (frame.x, frame.y, frame.angle)))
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
    with pytest.raises(PixRuntimeError) as err:
        ex.run(parse(source))
    return err.value, ex


def close(got, want):
    assert len(got) == len(want)
    for g, w in zip(got, want):
        assert g == pytest.approx(w, abs=1e-9)


def test_a_quarter_turn_swaps_the_axes_about_the_origin():
    _, seen = run("FRAME 10 20 angle=90\n  PROBE 3 4\nEND")
    assert seen == [(6.0, 23.0)]      # x' = 10 - 4, y' = 20 + 3, exactly


@pytest.mark.parametrize("angle,expected", [(180, (7, 16)), (270, (14, 17)), (-90, (14, 17)),
                                            (360, (13, 24)), (450, (6, 23))])
def test_multiples_of_ninety_degrees_are_exact(angle, expected):
    _, seen = run(f"FRAME 10 20 angle={angle}\n  PROBE 3 4\nEND")
    assert seen == [tuple(map(float, expected))]


def test_the_angle_is_clockwise_on_the_screen_like_fit_rect():
    # a part whose long side points down-right at 30 degrees: its own x axis is that side
    _, seen = run("FRAME 100 100 angle=30\n  PROBE 10 0\nEND")
    close(seen[0], (100 + 10 * math.cos(math.radians(30)), 100 + 10 * math.sin(math.radians(30))))


def test_the_other_axis_points_ninety_degrees_further():
    _, seen = run("FRAME 0 0 angle=30\n  PROBE 0 10\nEND")
    close(seen[0], (-10 * math.sin(math.radians(30)), 10 * math.cos(math.radians(30))))


def test_the_angle_is_an_expression():
    _, seen = run("SET a 45\nFRAME 0 0 angle=($a * 2)\n  PROBE 1 0\nEND")
    close(seen[0], (0.0, 1.0))


def test_zero_angle_is_the_translation_frame():
    _, rotated = run("FRAME 10.25 20.5 angle=0\n  PROBE 3 4\n  WHOLE 3 4\nEND")
    _, plain = run("FRAME 10.25 20.5\n  PROBE 3 4\n  WHOLE 3 4\nEND")
    assert rotated == plain == [(13.25, 24.5), (13, 25)]


def test_whole_number_parameters_round_the_turned_position_to_a_pixel():
    _, seen = run("FRAME 10 20 angle=45\n  WHOLE 10 0\nEND")
    assert seen == [(17, 27)]         # 10 + 7.07, 20 + 7.07


def test_both_ends_of_a_segment_follow():
    _, seen = run("FRAME 5 5 angle=90\n  SEGMENT 0 0 10 0\nEND")
    assert seen == [(5.0, 5.0, 5.0, 15.0)]


def test_nested_frames_add_their_angles_and_turn_their_offsets():
    # inner origin: (10, 0) + turn90(5, 0) = (10, 5); angle 90 - 90 = 0
    _, seen = run("FRAME 10 0 angle=90\n  FRAME 5 0 angle=-90\n    PROBE 1 0\n  END\n  PROBE 1 0\nEND")
    assert seen == [(11.0, 5.0), (10.0, 1.0)]


def test_an_unrotated_frame_inside_a_rotated_one_still_turns():
    _, seen = run("FRAME 0 0 angle=90\n  FRAME 10 0\n    PROBE 1 0\n  END\nEND")
    assert seen == [(0.0, 11.0)]


def test_a_rotated_frame_inside_a_translated_one_starts_at_its_origin():
    _, seen = run("FRAME 100 200\n  FRAME 10 0 angle=90\n    PROBE 1 0\n  END\nEND")
    assert seen == [(110.0, 201.0)]


def test_positions_left_at_their_default_stay_unset_and_the_rest_follow():
    _, seen = run("FRAME 1 1 angle=90\n  MAYBE\nEND")
    assert seen == [(None, None)]


def test_a_position_given_without_its_partner_is_an_error():
    err, _ = error_of("FRAME 1 1 angle=90\n  MAYBE 5\nEND")
    assert "[MAYBE]" in str(err) and "needs both x and y" in str(err)


def test_a_single_axis_position_cannot_be_turned():
    err, _ = error_of("FRAME 1 1 angle=30\n  SLIDE 1 2\nEND")
    assert "[SLIDE]" in str(err) and "one axis" in str(err)


def test_a_single_axis_position_is_fine_without_rotation():
    _, seen = run("FRAME 10 20 angle=0\n  SLIDE 1 2\nEND")
    assert seen == [(11, 2)]


def test_a_command_with_a_rectangle_is_refused_and_told_what_to_do():
    err, _ = error_of("FRAME 10 20 angle=30\n  SIZED 1 2 3 4\nEND")
    assert err.line == 2
    text = str(err)
    assert "[SIZED]" in text and "rotated FRAME" in text and "angle 30" in text
    assert "ROTATE" in text and "PROBE" in text and "FRAMED" in text      # what to do instead


def test_the_refusal_lists_the_commands_that_do_follow_a_rotation():
    err, _ = error_of("FRAME 0 0 angle=15\n  SIZED 1 2 3 4\nEND")
    assert "Commands that follow it: FRAMED, MAYBE, PROBE, SEGMENT, SLIDE, WHOLE" in str(err)


def test_the_same_command_runs_in_a_frame_that_is_not_rotated():
    _, seen = run("FRAME 10 20 angle=0\n  SIZED 1 2 3 4\nEND\nFRAME 1 1\n  SIZED 1 2 3 4\nEND")
    assert seen == [(11, 22, 3, 4), (2, 3, 3, 4)]


def test_two_frames_that_cancel_out_do_not_refuse_it():
    _, seen = run("FRAME 0 0 angle=30\n  FRAME 0 0 angle=-30\n    SIZED 1 2 3 4\n  END\nEND")
    assert seen == [(1, 2, 3, 4)]


def test_a_command_without_positions_is_untouched_in_a_rotated_frame():
    _, seen = run("FRAME 10 20 angle=30\n  NOTHING 1 2\nEND")
    assert seen == [(1, 2)]


def test_a_command_that_reads_the_frame_gets_it_and_keeps_its_own_arguments():
    _, seen = run("FRAME 10 20 angle=30\n  FRAMED 1 2\nEND")
    assert seen == [(1, 2, (10.0, 20.0, 30.0))]


def test_the_frame_is_only_handed_over_while_the_command_runs():
    ex, seen = run("FRAME 10 20 angle=30\n  FRAMED 1 2\nEND\nFRAMED 1 2\nFRAME 1 1\n  FRAMED 1 2\nEND")
    assert seen[1] == (1, 2, None)
    assert seen[2] == (2, 3, None)           # translation only: the executor shifts, no frame
    assert "frame" not in ex.context


def test_a_roi_inside_a_rotated_frame_is_refused():
    err, _ = error_of("ALLOC img 50 50 1 u8 0\nUSE img\nFRAME 10 10 angle=20\n  ROI 0 0 20 20\n"
                      "  ROI_RESET\nEND")
    assert err.line == 4
    assert "[ROI]" in str(err) and "angle 20" in str(err) and "axis-aligned" in str(err)


def test_a_roi_outside_the_rotated_frame_and_a_frame_inside_a_roi_are_fine():
    _, seen = run("ALLOC img 50 50 1 u8 0\nUSE img\nFRAME 5 5 angle=20\nEND\n"
                  "ROI 0 0 30 30\n  FRAME 2 2 angle=90\n    PROBE 1 0\n  END\nROI_RESET")
    assert seen == [(2.0, 3.0)]


def test_a_roi_region_resets_the_rotation_inside_it():
    # the only rotated frame is outside the ROI body; its crop has coordinates of its own
    _, seen = run("ALLOC img 50 50 1 u8 0\nUSE img\nROI 0 0 30 30\n  PROBE 1 2\nROI_RESET")
    assert seen == [(1.0, 2.0)]


def test_functions_called_inside_a_rotated_frame_inherit_it():
    _, seen = run("FUNC TOUCH()\n  PROBE 1 0\nENDFUNC\nFRAME 10 0 angle=90\n  TOUCH\nEND\nTOUCH")
    assert seen == [(10.0, 1.0), (1.0, 0.0)]


@pytest.mark.parametrize("signal", ["BREAK", "CONTINUE"])
def test_leaving_the_block_restores_the_rotation(signal):
    ex, seen = run("REPEAT 2\n  IF $ITER == 0\n    FRAME 10 0 angle=90\n"
                   f"      {signal}\n    END\n  ENDIF\n  PROBE 1 0\nEND")
    assert seen == ([(1.0, 0.0)] if signal == "CONTINUE" else [])
    assert ex.origins.entries == ()


def test_an_error_inside_a_rotated_frame_restores_the_rotation():
    err, ex = error_of("FRAME 10 0 angle=90\n  SIZED 1 2 3 4\nEND")
    assert ex.origins.entries == ()


@pytest.mark.parametrize("value", ['"x"', "true", "$huge"])
def test_the_angle_must_be_a_finite_number(value):
    err, _ = error_of(f"SET huge 1e999\nFRAME 0 0 angle={value}\nEND")
    assert "[FRAME] the angle must be a finite number" in str(err)


def test_the_origin_stays_finite_when_the_offset_is_turned():
    err, _ = error_of("FRAME 1e308 1e308 angle=45\n  FRAME 1e308 1e308\n    PROBE 1 1\n  END\nEND")
    assert "[FRAME] the origin must stay finite" in str(err)
