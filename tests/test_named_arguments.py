"""Named arguments: binding them to parameters, at the registry and in a running pipeline."""
import inspect

import numpy as np
import pytest

from pixlang.commands import ArgumentError, CommandRegistry, registry
from pixlang.executor import Executor
from pixlang.parser import PixRuntimeError, parse

GRAY = np.full((20, 30), 100, dtype=np.uint8)
PRELUDE = "ALLOC img 30 20 1 u8 100\nUSE img\n"
PRELUDE_LINES = 2


def run(source):
    ex = Executor(registry=registry)
    ex.run(parse(PRELUDE + source))
    return ex


def error_of(source):
    with pytest.raises(PixRuntimeError) as err:
        run(source)
    return err.value


def test_gaps_before_a_named_argument_take_their_defaults():
    assert registry.bind("CALIPER", [20, 50, 160, 1], {"min_edges": 0}) == [
        20, 50, 160, 1, "h", "any", 20.0, 1.0, 0]


def test_named_arguments_come_out_in_parameter_order():
    assert registry.bind("THRESHOLD", [], {"mode": "inv", "value": 120}) == [120, "inv"]


def test_nothing_is_added_after_the_last_named_argument():
    assert registry.bind("CALIPER", [1, 2, 3, 4], {"direction": "v"}) == [1, 2, 3, 4, "v"]


def test_without_names_the_positional_list_is_untouched():
    args = [1, 2]
    assert registry.bind("RESIZE", args, {}) == [1, 2]
    assert registry.bind("RESIZE", args, None) == [1, 2]


def test_invoke_accepts_named_arguments():
    out = registry.invoke("THRESHOLD", GRAY, [], {"vars": {}}, named={"value": 50, "mode": "binary"})
    assert out.min() == out.max() == 255


def test_unknown_name_suggests_the_closest_parameter_and_prints_usage():
    with pytest.raises(ArgumentError) as err:
        registry.bind("CALIPER", [1, 2, 3, 4], {"polaritty": "dark_to_bright"})
    text = str(err.value)
    assert "[CALIPER] unknown argument 'polaritty'. Did you mean: polarity?" in text
    assert "Usage: CALIPER <x:int>" in text
    assert err.value.argument == "polaritty"


def test_unknown_name_without_a_close_match_adds_no_suggestion():
    with pytest.raises(ArgumentError) as err:
        registry.bind("THRESHOLD", [1], {"zzzz": 1})
    assert "Did you mean" not in str(err.value)


def test_name_already_given_positionally_is_refused():
    with pytest.raises(ArgumentError, match="'value' is already given as positional argument 1"):
        registry.bind("THRESHOLD", [100], {"value": 120})


def test_required_parameter_may_be_named_but_not_left_out():
    assert registry.bind("RESIZE", [], {"height": 5, "width": 4}) == [4, 5]
    with pytest.raises(ArgumentError, match="missing required argument 'width'"):
        registry.bind("RESIZE", [], {"height": 5})


def test_required_parameter_after_the_named_ones_is_still_required():
    with pytest.raises(ArgumentError, match="missing required argument 'h'"):
        registry.bind("CALIPER", [1, 2, 3], {"direction": "v"})


def test_variadic_tail_cannot_be_named():
    local = CommandRegistry()

    @local.register("SUM")
    def cmd_sum(image, scale: int, *rest):
        return image

    assert local.bind("SUM", [2, 3, 4], {}) == [2, 3, 4]
    with pytest.raises(ArgumentError, match="unknown argument 'rest'"):
        local.bind("SUM", [2], {"rest": 3})
    assert local.bind("SUM", [], {"scale": 2}) == [2]


def test_plugin_command_binds_by_its_own_parameter_names():
    local = CommandRegistry()

    @local.register("TINT", source="my_plugin")
    def cmd_tint(image, red: int = 0, green: int = 0, blue: int = 0):
        return image

    assert local.bind("TINT", [], {"blue": 9}) == [0, 0, 9]
    with pytest.raises(ArgumentError, match="Did you mean: green?"):
        local.bind("TINT", [], {"gren": 1})


def test_pipeline_sets_a_late_optional_parameter_by_name():
    ex = run("THRESHOLD 120 mode=inv")
    assert (ex.image == 255).all()      # 100 < 120 inverted binary is white


def test_pipeline_calls_a_command_by_names_only():
    ex = run("RESIZE height=10 width=6")
    assert ex.image.shape == (10, 6)


def test_variables_and_expressions_are_valid_values():
    ex = run("SET w 12\nRESIZE width=$w height=($w / 2)")
    assert ex.image.shape == (6, 12)


def test_named_values_work_across_a_continuation():
    ex = run("RESIZE \\\n   height=10 \\\n   width=6")
    assert ex.image.shape == (10, 6)


def test_unknown_name_in_a_pipeline_points_at_the_name():
    err = error_of("THRESHOLD 120 mdoe=inv")
    assert (err.line, err.col) == (1 + PRELUDE_LINES, 15)
    assert "unknown argument 'mdoe'. Did you mean: mode?" in str(err)
    assert "Usage: THRESHOLD" in str(err)


def test_repeated_positional_is_reported_at_the_name():
    err = error_of("THRESHOLD 120 value=3")
    assert (err.line, err.col) == (1 + PRELUDE_LINES, 15)
    assert "already given as positional argument 1" in str(err)


def test_missing_required_parameter_is_reported_on_the_command():
    err = error_of("RESIZE height=10")
    assert (err.line, err.col) == (1 + PRELUDE_LINES, 1)
    assert "missing required argument 'width'" in str(err)


def test_coercion_errors_still_name_the_parameter():
    err = error_of("RESIZE width=abc height=3")
    assert "parameter 'width' expects int" in str(err)


SCALE_TO = "FUNC SCALE_TO(width, height)\n    RESIZE $width $height\nENDFUNC\n"


def test_func_commands_take_named_arguments():
    assert run(SCALE_TO + "SCALE_TO height=4 width=8").image.shape == (4, 8)


def test_func_named_arguments_are_checked_against_its_parameters():
    err = error_of(SCALE_TO + "SCALE_TO width=8 hieght=4")
    assert (err.line, err.col) == (4 + PRELUDE_LINES, 18)
    assert "unknown argument 'hieght'. Did you mean: height?" in str(err)
    assert "Usage: SCALE_TO <width> <height>" in str(err)
    assert "missing required argument 'height'" in str(error_of(SCALE_TO + "SCALE_TO width=8"))
    assert "already given as positional argument 1" in str(
        error_of(SCALE_TO + "SCALE_TO 8 width=2 height=3"))


def test_func_mixes_positional_and_named():
    assert run(SCALE_TO + "SCALE_TO 8 height=4").image.shape == (4, 8)


def test_every_parameter_of_every_command_can_be_named():
    for info in registry.list_info():
        slots = info.slots
        if not slots:
            continue
        values = {s.name: object() for s in slots}
        assert registry.bind(info.name, [], values) == list(values.values()), info.name


SAMPLE_VALUES = {"int": 3, "float": 2.5, "str": "img", "bool": True}


def outcome(info, args, named):
    image = np.tile(np.linspace(0, 255, 40, dtype=np.uint8), (30, 1))
    ctx = {"vars": {}, "checkpoints": {}, "stats": {"command_times": {}}}
    try:
        result = registry.invoke(info.name, image, args, ctx, named=named)
    except (ValueError, TypeError, RuntimeError, OSError) as exc:
        return "error", type(exc).__name__, str(exc)
    pixels = result["_image"] if isinstance(result, dict) else result
    return "ok", np.asarray(pixels).tobytes(), sorted(ctx["vars"])


def test_naming_every_parameter_is_the_same_call_as_listing_them():
    checked = 0
    for info in registry.list_info():
        if info.paths or not info.slots:
            continue
        values = {s.name: SAMPLE_VALUES.get(p[1], 1) for s, p in zip(info.slots, info.params)}
        assert outcome(info, list(values.values()), None) == outcome(info, [], values), info.name
        checked += 1
    assert checked > 50


def test_every_command_signature_matches_its_slots():
    for info in registry.list_info():
        fixed = [p.name for p in inspect.signature(info.fn).parameters.values()
                 if p.name not in ("image", "_ctx") and p.kind is not p.VAR_POSITIONAL]
        assert [s.name for s in info.slots] == fixed, info.name


def test_every_parameter_of_every_command_parses_as_a_name():
    # the registry-level test above never goes through the lexer, which reads
    # a lone capital letter such as ADAPTIVE_THRESHOLD's C as a command
    checked = 0
    for info in registry.list_info():
        if not info.slots:
            continue
        names = [s.name for s in info.slots]
        command = parse(f"{info.name} " + " ".join(f"{n}=1" for n in names)).commands[0]
        assert list(command.named) == names, info.name
        checked += 1
    assert checked > 50


def test_uppercase_parameter_name_binds_and_runs():
    ex = run("ADAPTIVE_THRESHOLD 11 C=2")
    assert ex.image is not None
    assert registry.bind("ADAPTIVE_THRESHOLD", [11], {"C": 2}) == [11, 2]
