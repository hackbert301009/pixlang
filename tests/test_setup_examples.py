"""The build copies examples/ into the wheel; a link there must not smuggle another file in."""
import importlib.util
from pathlib import Path

import pytest
from helpers import symlink

SETUP = Path(__file__).resolve().parent.parent / "setup.py"


@pytest.fixture(scope="module")
def setup_module():
    setuptools = pytest.importorskip("setuptools")
    real = setuptools.setup
    setuptools.setup = lambda **kwargs: None       # importing setup.py would otherwise run a build
    try:
        spec = importlib.util.spec_from_file_location("pixlang_setup_under_test", SETUP)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        setuptools.setup = real
    return module


def test_plain_files_are_listed_and_pngs_left_out(setup_module, tmp_path):
    (tmp_path / "a.pxl").write_text("X", encoding="utf-8")
    (tmp_path / "b.jpg").write_bytes(b"J")
    (tmp_path / "skip.png").write_bytes(b"P")
    (tmp_path / "sub").mkdir()
    assert [p.name for p in setup_module.example_files(tmp_path)] == ["a.pxl", "b.jpg"]


def test_a_link_to_a_file_outside_stops_the_build(setup_module, tmp_path):
    examples = tmp_path / "examples"
    examples.mkdir()
    (tmp_path / "outside_secret.txt").write_text("SECRET", encoding="utf-8")
    symlink(tmp_path / "outside_secret.txt", examples / "leak.pxl")
    with pytest.raises(RuntimeError, match="leak.pxl"):
        setup_module.example_files(examples)


def test_a_link_to_a_file_inside_is_refused_too(setup_module, tmp_path):
    (tmp_path / "a.pxl").write_text("X", encoding="utf-8")
    symlink(tmp_path / "a.pxl", tmp_path / "alias.pxl")
    with pytest.raises(RuntimeError, match="alias.pxl"):
        setup_module.example_files(tmp_path)


def test_the_repository_examples_pass(setup_module):
    assert setup_module.example_files(SETUP.parent / "examples")
