"""Numbers the README states are computed, not remembered."""
import re
from pathlib import Path

from pixlang.commands import registry
from pixlang.linter import Linter

README = (Path(__file__).resolve().parent.parent / "README.md").read_text(encoding="utf-8")
LANGUAGE = (Path(__file__).resolve().parent.parent / "docs" / "LANGUAGE.md").read_text(encoding="utf-8")


def claimed(pattern):
    return [int(n) for n in re.findall(pattern, README)]


def test_command_count_matches_the_registry():
    assert claimed(r"\*\*(\d+) commands\*\*") == [len(registry)]


def test_rule_count_matches_the_linter():
    assert claimed(r"(\d+) rules\b") == [Linter(registry).rule_count]


def test_every_rule_is_in_the_readme_and_language_tables():
    from pixlang.linter import engine

    codes = sorted(set(re.findall(r"PX\d{3}", engine.__doc__)) - {"PX000"})
    for code in codes:
        assert f"| {code} |" in README, f"README rule table lacks {code}"
        assert f"| {code} |" in LANGUAGE, f"docs/LANGUAGE.md rule table lacks {code}"


def test_no_hard_coded_test_counts():
    assert not re.search(r"\b\d+ (tests|passing)\b|tests-\d+", README)
