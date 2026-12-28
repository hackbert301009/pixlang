"""Two inputs must never share one output file: --report templates and SAVE_EACH."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from pixlang import cli


@pytest.fixture
def tree(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for folder in ("a", "b"):
        (tmp_path / "in" / folder).mkdir(parents=True)
        cv2.imwrite(str(tmp_path / "in" / folder / "x.png"), np.full((10, 10), 50, np.uint8))
    return tmp_path


def batch(tmp_path, source, *argv):
    pipeline = tmp_path / "p.pxl"
    pipeline.write_text(source)
    try:
        cli.main(["batch", str(pipeline), *argv])
    except SystemExit as stop:
        return stop.code
    return 0


PIPELINE = 'LOAD_GLOB "in/*/x.png"\nCHECK 1 == 1\n'


def test_report_template_that_merges_two_inputs_is_refused_before_running(tree, capsys):
    assert batch(tree, PIPELINE, "--report", "rep/{stem}.json") == 2
    err = capsys.readouterr().err
    assert str(Path("rep") / "x.json") in err and "x.png" in err and "{parent}" in err
    assert not (tree / "rep").exists()


@pytest.mark.parametrize("field,names", [
    ("{parent}", {"a.json", "b.json"}),
    ("{path}", {"a__x.png.json", "b__x.png.json"}),
])
def test_parent_and_path_keep_equal_names_apart(tree, field, names):
    assert batch(tree, PIPELINE, "--report", f"rep/{field}.json") == 0
    assert {p.name for p in (tree / "rep").iterdir()} == names


def test_hash_is_eight_hex_digits_of_the_resolved_path(tree):
    import hashlib
    assert batch(tree, PIPELINE, "--report", "rep/{hash}.json") == 0
    expected = {hashlib.sha256(str((tree / "in" / d / "x.png").resolve()).encode()).hexdigest()[:8]
                + ".json" for d in "ab"}
    assert {p.name for p in (tree / "rep").iterdir()} == expected
    assert json.loads(next((tree / "rep").iterdir()).read_text(encoding="utf-8"))["verdict"] == "PASS"


def test_save_each_collision_is_refused_before_running(tree, capsys):
    source = PIPELINE + 'SAVE_EACH "out/{stem}.png"\n'
    assert batch(tree, source) == 2
    err = capsys.readouterr().err
    assert "SAVE_EACH" in err and str(Path("out") / "x.png") in err
    assert not (tree / "out").exists()


def test_save_each_with_parent_writes_both(tree):
    source = PIPELINE + 'SAVE_EACH "out/{parent}_{stem}.png"\n'
    assert batch(tree, source) == 0
    assert {p.name for p in (tree / "out").iterdir()} == {"a_x.png", "b_x.png"}


def test_a_collision_through_a_variable_is_caught_while_running(tree):
    source = "SET tag (1 + 1)\n" + PIPELINE + 'SAVE_EACH "out/{tag}.png"\n'
    assert batch(tree, source) == 2        # the second input errors instead of overwriting
    assert [p.name for p in (tree / "out").iterdir()] == ["2.png"]


def test_one_shared_report_file_without_fields_is_still_allowed(tree):
    assert batch(tree, PIPELINE, "--report", "rep.json") == 0
    assert len(json.loads(Path("rep.json").read_text(encoding="utf-8"))) == 2
