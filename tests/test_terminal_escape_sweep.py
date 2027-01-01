"""Every console command keeps the text a pipeline controls from driving the terminal."""
import re

import cv2
import numpy as np
import pytest

from pixlang import cli

HOSTILE = "\x1b]52;c;Zm9v\x07\x1b[2J\rX\u202eY\x9b"
# Tab and newline are layout; everything else that moves a cursor, rings a bell or reorders text is not
RAW_CONTROL = re.compile("[\x00-\x08\x0b-\x1f\x7f-\x9f\u200b-\u200f\u2028-\u202e\u2066-\u2069\ufeff]")

PIPELINES = {
    "nul_in_string": 'PRINT_INFO "a\x00b"\nMEASURE m 1 "u\x00"\n',
    "measure_unit": f'SET a 1\nMEASURE m $a "{HOSTILE}"\n',
    "measure_value": f'MEASURE m "{HOSTILE}"\n',
    "verdict": f'VERDICT FAIL "{HOSTILE}"\n',
    "check_message": f'CHECK 1 == 2 "{HOSTILE}"\n',
    "assert_message": f'ASSERT 1 == 2 "{HOSTILE}"\n',
    "print": f'PRINT "{HOSTILE}"\n',
    "include_missing": f'INCLUDE "{HOSTILE}.pxl"\n',
    "import_missing": f'IMPORT "{HOSTILE}.pxl" AS x\n',
    "load_missing": f'LOAD "{HOSTILE}.png"\n',
    "save_bad": f'LOAD "in.png"\nSAVE "{HOSTILE}.nope"\n',
    "unknown_command": 'NOPE\n',
    "unknown_variable": f'SET a "{HOSTILE}"\nSET b $missing_{HOSTILE[:3]}\n',
    "syntax_error": f'SET a "{HOSTILE}\n',
    "if_condition": f'SET a "{HOSTILE}"\nIF $a == "{HOSTILE}"\nSET b 1\nENDIF\n',
    "assert_passed": f'SET a "{HOSTILE}"\nASSERT $a == "{HOSTILE}"\n',
    "check_passed": f'SET a "{HOSTILE}"\nCHECK $a == "{HOSTILE}"\n',
    "label": f'LOAD "in.png"\nCHECKPOINT "{HOSTILE}"\n',
}

COMMANDS = {
    "run": ["run", "{p}"],
    "run_verbose": ["run", "{p}", "--verbose"],
    "run_profile": ["run", "{p}", "--verbose", "--profile"],
    "lint": ["lint", "{p}"],
    "link": ["link", "{p}"],
    "validate": ["validate", "{p}"],
    "batch": ["batch", "{p}"],
}


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    cv2.imwrite(str(tmp_path / "in.png"), np.full((20, 30, 3), 90, np.uint8))
    monkeypatch.chdir(tmp_path)
    return tmp_path


def assert_clean(text, where):
    found = RAW_CONTROL.search(text)
    assert found is None, f"{where}: raw {found.group()!r} in {text[max(0, found.start() - 40):found.end() + 20]!r}"


@pytest.mark.parametrize("command", COMMANDS)
@pytest.mark.parametrize("name", PIPELINES)
def test_no_console_command_prints_a_raw_control(workdir, capsys, name, command):
    (workdir / "p.pxl").write_text(PIPELINES[name], encoding="utf-8")
    argv = [a.format(p="p.pxl") for a in COMMANDS[command]]
    try:
        cli.main(argv)
    except SystemExit:
        pass
    out, err = capsys.readouterr()
    assert_clean(out, "stdout")
    assert_clean(err, "stderr")


def test_the_sweep_sees_a_raw_control_when_there_is_one():
    with pytest.raises(AssertionError):
        assert_clean("a\x1b[2Jb", "x")
