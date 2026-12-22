"""Parameter descriptions come from the docstring's Args section and reach the editor's metadata."""
from __future__ import annotations

import pytest

from pixlang.commands import CommandRegistry
from pixlang.commands.registry import ParamDoc, split_param_docs

DOC = """CROP x y  — cut a box.

Args:
    x (px): left edge of the box.
    y: top edge, counted
        from the top of the image.

Examples:
    CROP 1 2
"""


def test_args_section_is_split_off_with_units_and_continuations():
    body, docs = split_param_docs(DOC)
    assert docs == {"x": ParamDoc("px", "left edge of the box."),
                    "y": ParamDoc("", "top edge, counted from the top of the image.")}
    assert "Args:" not in body and "left edge" not in body
    assert body.startswith("CROP x y") and "Examples:" in body


def test_docstring_without_args_has_no_parameter_docs():
    body, docs = split_param_docs("NOOP  — nothing.\n\nSome body text.")
    assert docs == {} and body.endswith("Some body text.")


def test_registered_command_exposes_its_parameter_docs():
    r = CommandRegistry()

    @r.register("BOX")
    def box(image, x: int, y: int = 0):
        """BOX x [y]  — a box.

        Args:
            x (px): left edge.
        """
        return image

    assert r.get_info("BOX").param_docs == {"x": ParamDoc("px", "left edge.")}


@pytest.fixture
def client(tmp_path):
    pytest.importorskip("flask")
    from pixlang.editor.server import create_app
    app = create_app(tmp_path, token="t")
    with app.test_client() as c:
        c.environ_base["HTTP_X_PIXLANG_TOKEN"] = "t"
        yield c


def test_language_listing_carries_description_unit_and_choices(client):
    commands = {c["name"]: c for c in client.get("/api/language").get_json()["commands"]}
    (ksize,) = commands["BLUR"]["params"]
    assert ksize["doc"] and "Args:" not in commands["BLUR"]["doc"]
    assert ksize["unit"] == "px"
    assert isinstance(ksize["choices"], list)
    mode = commands["THRESHOLD"]["params"][1]
    assert "binary" in mode["choices"]


def declared(info):
    return [p.name for p in info.arguments]


def all_commands():
    from pixlang.commands import registry
    return sorted(registry.list_commands())


@pytest.mark.parametrize("name", all_commands())
def test_every_parameter_of_every_command_has_a_description(name):
    from pixlang.commands import registry
    info = registry.get_info(name)
    missing = [p for p in declared(info) if not (info.param_docs.get(p) and info.param_docs[p].text)]
    assert missing == [], f"{name}: no description for {missing}"


def test_documented_parameters_are_declared_parameters():
    from pixlang.commands import registry
    for info in registry.list_info():
        unknown = sorted(set(info.param_docs) - set(declared(info)))
        assert unknown == [], f"{info.name}: Args describes {unknown}, which it does not take"


def test_descriptions_are_short_enough_for_a_tooltip():
    from pixlang.commands import registry
    for info in registry.list_info():
        for pname, doc in info.param_docs.items():
            assert doc.text and doc.text == doc.text.strip(), f"{info.name}.{pname}"
            assert len(doc.text) <= 160, f"{info.name}.{pname} is too long for a tooltip"


@pytest.mark.parametrize("name", all_commands())
def test_help_has_a_summary_line_and_no_free_form_parameter_section(name):
    from pixlang.commands import registry
    doc = registry.get(name).__doc__ or ""
    first = doc.strip().splitlines()[0]
    assert first.startswith(name) and " — " in first, f"{name}: the first line is not 'NAME args — description'"
    assert "Parameters:" not in doc, f"{name}: describe parameters in an Args: section"
