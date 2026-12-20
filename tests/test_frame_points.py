"""Commands declare which parameters are image positions; FRAME shifts exactly those."""
from pathlib import Path

import pytest

from pixlang.commands import registry
from pixlang.commands.frames import POSITION_PARAM_NAMES
from pixlang.commands.registry import CommandRegistry

LANGUAGE = (Path(__file__).resolve().parent.parent / "docs" / "LANGUAGE.md").read_text(encoding="utf-8")

DECLARED = {
    "CALIBRATE_FROM": (("x1", "y1"), ("x2", "y2")),
    "CALIPER": (("x", "y"),),
    "CROP": (("x", "y"),),
    "DRAW_TEXT": (("x", "y"),),
    "FIND_TEMPLATE": (("search_x", "search_y"),),
    "LINE_PROFILE": (("x1", "y1"), ("x2", "y2")),
    "WARP_PERSPECTIVE": (("x1", "y1"), ("x2", "y2"), ("x3", "y3"), ("x4", "y4")),
}


def test_the_commands_that_declare_positions():
    declared = {info.name: info.points for info in registry.list_info() if info.points}
    assert declared == DECLARED


def test_how_each_command_follows_a_rotated_frame():
    follows = {info.name: info.rotation for info in registry.list_info() if info.points}
    assert follows == {
        "CALIBRATE_FROM": "points", "CALIPER": "frame", "DRAW_TEXT": "points",
        "LINE_PROFILE": "points", "WARP_PERSPECTIVE": "points",
        "CROP": None, "FIND_TEMPLATE": None}


def test_an_unknown_rotation_mode_is_refused():
    local = CommandRegistry()
    with pytest.raises(ValueError, match="rotation must be one of points, frame, got 'turn'"):
        @local.register("TURNED", points=(("x", "y"),), rotation="turn")
        def cmd_turned(image, x: int, y: int):
            return image


def test_no_command_with_a_position_like_parameter_forgets_to_declare():
    forgotten = {info.name: info.undeclared_points for info in registry.list_info()
                 if info.undeclared_points}
    assert forgotten == {}


def test_every_position_like_name_in_the_registry_is_covered_by_a_declaration():
    for info in registry.list_info():
        declared = {name for pair in info.points or () for name in pair if name}
        named_like_positions = {name for name, _, _ in info.params} & POSITION_PARAM_NAMES
        assert named_like_positions <= declared, info.name


def test_a_command_with_position_like_names_can_say_it_has_no_positions():
    local = CommandRegistry()

    @local.register("SPEC", points=())
    def cmd_spec(image, x: int, y: int):
        return image

    @local.register("FORGOT")
    def cmd_forgot(image, x: int, y: int):
        return image

    assert local.get_info("SPEC").undeclared_points == []
    assert local.get_info("FORGOT").undeclared_points == ["x", "y"]


def test_a_declaration_must_name_existing_parameters():
    local = CommandRegistry()
    with pytest.raises(ValueError, match="BAD has no parameter 'z' to mark as a position"):
        @local.register("BAD", points=(("x", "z"),))
        def cmd_bad(image, x: int, y: int):
            return image


@pytest.mark.parametrize("points,message", [
    ((("x",),), "must be pairs"),
    (((None, None),), "names no parameter"),
    ((("x", "y"), ("x", "y")), "'x' is declared twice"),
    ("xy", "must be a sequence of pairs"),
])
def test_malformed_declarations_are_refused(points, message):
    local = CommandRegistry()
    with pytest.raises(ValueError, match=message):
        @local.register("BAD", points=points)
        def cmd_bad(image, x: int, y: int):
            return image


def test_a_variadic_or_text_parameter_cannot_be_a_position():
    local = CommandRegistry()
    with pytest.raises(ValueError, match="variadic"):
        @local.register("BAD", points=(("x", None),))
        def cmd_bad(image, *x):
            return image
    with pytest.raises(ValueError, match="must be a number"):
        @local.register("BAD2", points=(("x", "y"),))
        def cmd_bad2(image, x: int, y: str):
            return image


def test_one_axis_can_be_declared_alone():
    local = CommandRegistry()

    @local.register("SLIDE", points=(("x", None),))
    def cmd_slide(image, x: int, y: int):
        return image

    assert local.get_info("SLIDE").shifted([5, 7], 10, 20) == [15, 7]


def test_shifted_adds_the_origin_to_each_declared_pair():
    info = registry.get_info("CALIPER")
    assert info.shifted([10, 20, 30, 40, "v"], 100, 200) == [110, 220, 30, 40, "v"]


def test_whole_number_positions_move_by_the_origin_rounded_to_a_pixel():
    info = registry.get_info("CALIPER")
    assert info.shifted([10, 20, 30, 40], 100.4, 200.6) == [110, 221, 30, 40]
    assert info.shifted([10, 20, 30, 40], 100.5, -0.5) == [111, 20, 30, 40]


def test_fractional_positions_move_by_the_exact_origin():
    info = registry.get_info("LINE_PROFILE")
    assert info.shifted([1.5, 2.5, 3.5, 4.5], 0.25, 0.5) == [1.75, 3.0, 3.75, 5.0]


def test_a_position_that_is_not_a_whole_number_still_fails_in_the_command():
    info = registry.get_info("CALIPER")
    assert info.shifted([10.5, 20, 30, 40], 100, 0)[0] == 110.5


def test_omitted_positions_use_their_default_and_move_with_the_frame():
    info = registry.get_info("DRAW_TEXT")
    assert info.shifted(["hi"], 100, 200)[:3] == ["hi", 110, 230]
    assert info.shifted(["hi", 5], 100, 200)[:3] == ["hi", 105, 230]


def test_a_position_left_unset_stays_unset():
    info = registry.get_info("FIND_TEMPLATE")
    assert info.shifted(["t.png", 0.8], 5, 5) == ["t.png", 0.8]


def test_sizes_and_other_values_are_never_shifted():
    info = registry.get_info("WARP_PERSPECTIVE")
    args = [0, 0, 10, 0, 10, 10, 0, 10, 64, 48]
    assert info.shifted(args, 100, 200) == [100, 200, 110, 200, 110, 210, 100, 210, 64, 48]


def test_numeric_text_is_shifted_and_other_text_is_left_for_the_command_to_reject():
    info = registry.get_info("CROP")
    assert info.shifted(["10", "abc", 5, 5], 1, 1)[:2] == [11, "abc"]


def test_no_shift_returns_the_arguments_as_given():
    info = registry.get_info("CROP")
    args = ["10", 2, 3, 4]
    assert info.shifted(args, 0, 0) == args


def test_the_language_reference_lists_every_command_that_declares_positions():
    section = LANGUAGE.split("### FRAME", 1)[1].split("## 5. Control flow", 1)[0]
    for name in DECLARED:
        assert f"`{name}`" in section, name
