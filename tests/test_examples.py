"""End-to-end: the showcase examples run, link and lint cleanly."""
from pathlib import Path

import pytest
from helpers import REPO_ROOT

from pixlang.commands import registry
from pixlang.executor import Executor
from pixlang.linker import link
from pixlang.linter import Linter, Severity
from pixlang.parser import parse

EXAMPLE_DIR = REPO_ROOT / "examples" / "v05"
EXAMPLES = sorted(EXAMPLE_DIR.glob("*.pxl"))
NEEDS_A_MODEL = {"detect.pxl"}      # test_ml_example.py runs it against a generated model


@pytest.fixture(autouse=True)
def _from_repo_root(monkeypatch):
    """The examples name their images and outputs relative to the repository root."""
    monkeypatch.chdir(REPO_ROOT)


@pytest.mark.parametrize("path", [p for p in EXAMPLES if p.name not in NEEDS_A_MODEL],
                         ids=lambda p: p.name)
def test_example_runs(path):
    out = EXAMPLE_DIR / "out" / f"{path.stem}.png"
    out.unlink(missing_ok=True)
    Executor(registry=registry, pipeline_path=path).run(parse(path.read_text(), filename=str(path)))
    assert out.exists()
    out.unlink()


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.name)
def test_example_links_and_lints(path):
    prog = link(path, registry=registry)
    assert not prog.errors
    errors = [d for d in Linter(registry).lint_file(path) if d.severity == Severity.ERROR]
    assert not errors, [str(e) for e in errors]


def test_linked_example_runs():
    path = EXAMPLE_DIR / "functions_modules.pxl"
    prog = link(path, registry=registry)
    ex = Executor(registry=registry)
    ex.run(prog)
    assert ex.context["vars"]["calls"] == 3
    (EXAMPLE_DIR / "out" / "functions_modules.png").unlink(missing_ok=True)
