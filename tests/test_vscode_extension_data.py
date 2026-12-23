"""The VS Code extension's generated files follow the command registry."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

pytest.importorskip("flask")

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def generator():
    spec = importlib.util.spec_from_file_location(
        "gen_vscode_extension", ROOT / "scripts" / "gen_vscode_extension.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_committed_files_match_the_registry(generator):
    for path, expected in generator.generated_files().items():
        assert path.read_text(encoding="utf-8") == expected, (
            f"{path.relative_to(ROOT)} is stale: run python scripts/gen_vscode_extension.py")


def test_every_builtin_command_is_in_the_data_and_the_grammar(generator):
    from pixlang import registry
    data = json.loads(generator.COMMANDS_JSON.read_text(encoding="utf-8"))
    grammar = generator.GRAMMAR_JSON.read_text(encoding="utf-8")
    builtin = {info.name for info in registry.list_info() if info.source == "builtin"}
    assert {c["name"] for c in data["commands"]} == builtin
    for name in builtin:
        assert name in grammar


def test_every_keyword_has_a_scope(generator):
    from pixlang.parser.lexer import KEYWORDS
    generator.classify_keywords(KEYWORDS)
    with pytest.raises(SystemExit, match="NEW_WORD"):
        generator.classify_keywords(set(KEYWORDS) | {"NEW_WORD"})


def test_check_mode_reports_a_stale_file(generator, tmp_path, monkeypatch, capsys):
    stale = tmp_path / "commands.json"
    stale.write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(generator, "generated_files", lambda: {stale: "{\"a\": 1}\n"})
    assert generator.main(["--check"]) == 1
    assert stale.read_text(encoding="utf-8") == "{}\n"
    assert generator.main([]) == 0
    assert stale.read_text(encoding="utf-8") == "{\"a\": 1}\n"
