"""The shipped examples and the documentation's code blocks must not trip the newer lint checks."""
import re

import pytest
from helpers import REPO_ROOT

from pixlang.commands import registry
from pixlang.linter import Linter, Severity
from pixlang.parser import parse

EXAMPLES = sorted((REPO_ROOT / "examples").rglob("*.pxl"))
DOCS = [REPO_ROOT / "README.md", *sorted((REPO_ROOT / "docs").glob("*.md"))]
FENCE = re.compile(r"```(?:pxl|pixlang)?\n(.*?)```", re.S)

# Findings the examples already had when these checks were added. A new
# warning on an example is a false positive until proven otherwise.
KNOWN_FINDINGS = {
    ("examples/composite_overlay.pxl", "PX011", Severity.ERROR),
    ("examples/preprocess.pxl", "PX001", Severity.ERROR),
    ("examples/preprocess.pxl", "PX002", Severity.WARNING),
    ("examples/v05/dataset/check_bar.pxl", "PX002", Severity.WARNING),
    ("examples/v05/dataset/check_bar.pxl", "PX005", Severity.ERROR),
    ("examples/v05/lib/filters.pxl", "PX002", Severity.WARNING),
}

NEW_CHECKS = {("PX004", Severity.WARNING), ("PX022", Severity.WARNING), ("PX005", Severity.WARNING), ("PX019", Severity.WARNING),
              ("PX014", Severity.WARNING),
              ("PX020", Severity.WARNING)}
KNOWN_DOC_FINDINGS = {"LANGUAGE.md": {"PX016": 1}}


def test_examples_lint_as_before():
    found = set()
    for path in EXAMPLES:
        for d in Linter(registry).lint_file(path):
            if d.severity is not Severity.INFO:
                found.add((path.relative_to(REPO_ROOT).as_posix(), d.code, d.severity))
    assert found == KNOWN_FINDINGS


@pytest.mark.parametrize("path", DOCS, ids=lambda p: p.name)
def test_documentation_examples_do_not_trip_the_newer_checks(path):
    noisy = []
    for block in FENCE.findall(path.read_text(encoding="utf-8")):
        try:
            pipeline = parse(block)
        except SyntaxError:
            continue
        noisy += [d for d in Linter(registry).lint(pipeline)
                  if (d.code, d.severity) in NEW_CHECKS]
    assert not noisy, [str(d) for d in noisy]


@pytest.mark.parametrize("path", DOCS, ids=lambda p: p.name)
def test_documentation_examples_keep_their_missing_value_warnings(path):
    found = {}
    for block in FENCE.findall(path.read_text(encoding="utf-8")):
        try:
            pipeline = parse(block)
        except SyntaxError:
            continue
        for d in Linter(registry).lint(pipeline):
            if d.code == "PX016":
                found[d.code] = found.get(d.code, 0) + 1
    assert found == KNOWN_DOC_FINDINGS.get(path.name, {})
