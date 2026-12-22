"""A bare word in a fixed-choice parameter is that word, whatever variables exist."""
import cv2
import numpy as np
import pytest

from pixlang.commands import registry
from pixlang.commands.registry import CommandRegistry
from pixlang.executor import Executor
from pixlang.parser import parse


@pytest.fixture
def png(tmp_path):
    path = tmp_path / "step.png"
    img = np.zeros((20, 80), np.uint8)
    img[:, 40:] = 200
    cv2.imwrite(str(path), img)
    return path


def run(source, png):
    ex = Executor(registry=registry)
    ex.run(parse(f'LOAD "{png.as_posix()}"\n{source}'))
    return ex


def test_a_variable_named_like_a_choice_does_not_replace_the_word(png):
    ex = run("SET h 100\nCALIPER 10 0 60 10 h any 20 1.0\n", png)
    assert ex.context["vars"]["cal_n"] == 1


def test_the_function_parameter_case(png):
    source = ("FUNC SCAN(h)\n  CALIPER 10 0 60 $h h any 20 1.0\nENDFUNC\n"
              "SCAN 10\n")
    assert run(source, png).context["vars"]["cal_n"] == 1


def test_a_named_argument_is_protected_too(png):
    ex = run("SET v 5\nSET h 100\nCALIPER 10 0 60 10 direction=h polarity=any\n", png)
    assert ex.context["vars"]["cal_n"] == 1


def test_dollar_still_reads_the_variable(png):
    ex = run('SET d "v"\nCALIPER 10 0 60 10 $d any 20 1.0 0\n', png)
    assert ex.context["vars"]["cal_n"] == 0       # scanned vertically: no edge across rows


def test_choice_words_are_case_insensitive_like_the_commands(png):
    ex = run("SET H 100\nCALIPER 10 0 60 10 H any 20 1.0\n", png)
    assert ex.context["vars"]["cal_n"] == 1


def test_other_parameters_still_read_variables(png):
    ex = run("SET x 10\nCALIPER x 0 60 10\n", png)
    assert ex.context["vars"]["cal_n"] == 1


def test_choices_are_validated_at_registration():
    local = CommandRegistry()
    with pytest.raises(ValueError, match="no parameter 'nope'"):
        @local.register("A", choices={"nope": ("a",)})
        def a(image, mode: str = "a"):
            return image
    with pytest.raises(ValueError, match="text parameter"):
        @local.register("B", choices={"n": ("a",)})
        def b(image, n: int = 1):
            return image
    with pytest.raises(ValueError, match="non-empty"):
        @local.register("C", choices={"mode": ()})
        def c(image, mode: str = "a"):
            return image
    with pytest.raises(ValueError, match="non-empty"):
        @local.register("D", choices={"mode": "ab"})
        def d(image, mode: str = "a"):
            return image


def test_every_parameter_that_validates_against_a_fixed_set_declares_it(tmp_path, monkeypatch):
    """Probe each text parameter with a word no set contains and read the complaint."""
    monkeypatch.chdir(tmp_path)         # path parameters get the probe word and SAVE writes it
    undeclared = []
    for info in registry.list_info():
        if info.source != "builtin":
            continue
        for index, (param, (_, type_name, _)) in enumerate(zip(info.arguments, info.params)):
            if type_name != "str":
                continue
            if param.name in info.choices:
                continue
            if _complains_about_the_word(info, index):
                undeclared.append(f"{info.name}.{param.name}")
    assert undeclared == []


def _complains_about_the_word(info, index) -> bool:
    image = np.full((20, 20, 3), 100, np.uint8)
    args = []
    for i, p in enumerate(info.arguments):
        if i == index:
            args.append("zzz_not_a_choice")
        elif p.name in info.choices:
            args.append(info.choices[p.name][0])
        elif p.default is not p.empty and p.default is not None:
            args.append(p.default)
        else:
            args.append(1 if "int" in str(p.annotation) or "float" in str(p.annotation) else "x")
    ctx = {"vars": {}, "checkpoints": {}}
    try:
        registry.invoke(info.name, image, args[:index + 1] if index >= info.arity[0] else args, ctx)
    except Exception as exc:                # a probe: any complaint that lists words counts
        text = str(exc)
        return "zzz_not_a_choice" in text and any(
            marker in text for marker in ("must be one of", "Valid", "is not one of", "must be"))
    return False


def test_language_payload_lists_choices(tmp_path):
    pytest.importorskip("flask")
    from pixlang.editor.server import create_app
    app = create_app(tmp_path, token="t")
    with app.test_client() as client:
        client.environ_base["HTTP_X_PIXLANG_TOKEN"] = "t"
        commands = {c["name"]: c for c in client.get("/api/language").get_json()["commands"]}
    assert commands["CALIPER"]["choices"] == {"direction": ["h", "v"],
                                              "polarity": ["any", "dark_to_bright", "bright_to_dark"],
                                              "edges": ["strongest", "outer", "first", "last"]}
    assert commands["LOAD"]["choices"] == {}


def lint_codes(source):
    from pixlang.linter import Linter
    return [d for d in Linter(registry).lint(parse(source)) if d.code == "PX018"]


def test_px018_flags_a_bare_variable_name_in_a_text_parameter():
    found = lint_codes('SET out 5\nLOAD "a.png"\nSAVE_RAW out\n')
    assert len(found) == 1 and "bare word out is also a variable" in found[0].message
    assert found[0].line == 3


def test_px018_leaves_choices_numbers_and_explicit_forms_alone():
    assert lint_codes('SET h 5\nLOAD "a.png"\nCALIPER 0 0 9 9 h any\n') == []
    assert lint_codes('SET k 5\nLOAD "a.png"\nBLUR k\n') == []
    assert lint_codes('SET out "o.raw"\nLOAD "a.png"\nSAVE_RAW $out\nSAVE_RAW "out"\n') == []
