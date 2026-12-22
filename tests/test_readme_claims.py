"""Numbers the README states are computed, not remembered."""
import re
from pathlib import Path

import pytest

from pixlang import cli
from pixlang.commands import registry
from pixlang.linter import Linter

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
LANGUAGE = (ROOT / "docs" / "LANGUAGE.md").read_text(encoding="utf-8")
TESTING = (ROOT / "docs" / "TESTING.md").read_text(encoding="utf-8")
COMMANDS = ("run", "batch", "test", "link", "lint", "watch", "validate", "commands", "plugins",
            "new", "editor")
OPTION = re.compile(r"--[a-z][a-z-]*")


def claimed(pattern):
    return [int(n) for n in re.findall(pattern, README)]


def test_command_count_matches_the_registry():
    assert claimed(r"\*\*(\d+) commands\*\*") == [len(registry)]


def test_rule_count_matches_the_linter():
    counts = claimed(r"(\d+)[ -]rules?\b")
    assert counts and set(counts) == {Linter(registry).rule_count}


def test_every_rule_is_in_the_readme_and_language_tables():
    from pixlang.linter import engine

    codes = sorted(set(re.findall(r"PX\d{3}", engine.__doc__)) - {"PX000"})
    for code in codes:
        assert f"| {code} |" in README, f"README rule table lacks {code}"
        assert f"| {code} |" in LANGUAGE, f"docs/LANGUAGE.md rule table lacks {code}"


def test_no_hard_coded_test_counts():
    assert not re.search(r"\b\d+ (tests|passing)\b|tests-\d+", README)


def usage_options(command, capsys):
    """The long options in the usage line of ``pixlang <command> --help``."""
    with pytest.raises(SystemExit):
        cli.main([command, "--help"])
    usage = capsys.readouterr().out.split("\n\n")[0]
    return set(OPTION.findall(usage)) - {"--help"}


def readme_cli_block():
    block = re.search(r"## CLI Reference\n\n```bash\n(.*?)```", README, re.S).group(1)
    commands = {}
    for line in block.splitlines():
        start = re.match(r"pixlang (\w+)", line)
        if start:
            current = commands.setdefault(start.group(1), set())
        current.update(OPTION.findall(line))
    return commands


@pytest.mark.parametrize("command", COMMANDS)
def test_readme_cli_reference_lists_exactly_the_options_of_each_command(command, capsys):
    assert readme_cli_block()[command] - {"--version"} == usage_options(command, capsys)


def test_testing_usage_block_lists_exactly_the_options_of_pixlang_test(capsys):
    block = re.search(r"```\n(pixlang test PIPELINE.*?)```", TESTING, re.S).group(1)
    assert set(OPTION.findall(block)) == usage_options("test", capsys)


def test_architecture_tree_lists_every_package():
    tree = re.search(r"## Architecture\n\n```\n(.*?)```", README, re.S).group(1)
    listed = set(re.findall(r"[├└]── (\w+)/", tree))
    packages = {p.name for p in (ROOT / "pixlang").iterdir()
                if (p / "__init__.py").exists()}
    assert listed == packages
