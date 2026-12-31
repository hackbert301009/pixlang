"""Nothing a pipeline or dataset can contain may drive the terminal."""
import io
import json
from dataclasses import replace

import cv2
import numpy as np
import pytest
from helpers import write_named

from pixlang import cli
from pixlang.display import escape_controls, escape_name, short_repr
from pixlang.testing import format_console, run_dataset
from pixlang.testing.results import Mismatch

OSC52 = "\x1b]52;c;Zm9v\x07"
CLEAR = "\x1b[2J\x1b[H"


def test_controls_are_written_out_not_dropped():
    assert escape_controls("a\x1b[2Jb\x07\r\x00\x9bz") == "a\\x1b[2Jb\\x07\\x0d\\x00\\x9bz"
    assert escape_controls("tab\there\nnext") == "tab\there\nnext"


def test_short_repr_escapes_text_but_not_when_asked_for_the_raw_form():
    assert short_repr(CLEAR) == "\\x1b[2J\\x1b[H"
    assert short_repr(CLEAR, escape=False) == CLEAR


def run_cli(tmp_path, source, *argv):
    pipeline = tmp_path / "p.pxl"
    pipeline.write_text(source)
    try:
        cli.main(["run", str(pipeline), *argv])
    except SystemExit as stop:
        return stop.code
    return 0


def no_raw_escape(text):
    return "\x1b]" not in text and "\x1b[2J" not in text and "\x07" not in text and "\r" not in text


def test_the_run_summary_escapes_measures_messages_and_units(tmp_path, capsys):
    source = (f'MEASURE s "{OSC52}" "{CLEAR}"\nSET v "{CLEAR}"\n'
              f'CHECK 1 == 2 "bad $v and {OSC52}"\n')
    assert run_cli(tmp_path, source, "--report", str(tmp_path / "r.json")) == 1
    out = capsys.readouterr().out
    assert no_raw_escape(out.replace("\x1b[9", "").replace("\x1b[0", "").replace("\x1b[1", ""))
    assert "\\x1b]52;c;Zm9v\\x07" in out
    doc = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    assert doc["results"][0]["value"] == OSC52                  # files keep the raw value
    assert doc["checks"][0]["message"].startswith("bad " + CLEAR)


def test_the_error_printer_escapes(tmp_path, capsys):
    missing = tmp_path / f"{CLEAR}.pxl"
    with pytest.raises(SystemExit):
        cli.main(["run", str(missing)])
    err = capsys.readouterr().err
    assert CLEAR not in err and "\\x1b[2J" in err


def test_dataset_console_escapes_names_and_mismatches(tmp_path):
    from inspection_data import LENIENT_PIPELINE, make_bars, write_pipeline
    bars = make_bars(tmp_path / "bars", good=(60,), bad=(52,))
    result = run_dataset(write_pipeline(tmp_path, LENIENT_PIPELINE), bars)
    images = list(result.images)
    images[0] = replace(images[0], mismatches=(Mismatch("verdict", OSC52),))
    text = format_console(replace(result, images=tuple(images)))
    assert OSC52 not in text and "\\x1b]52" in text


def test_batch_lines_escape_the_error(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cv2.imwrite(str(tmp_path / "a.png"), np.zeros((4, 4), np.uint8))
    pipeline = tmp_path / "p.pxl"
    pipeline.write_text(f'LOAD_GLOB "a.png"\nCHECK 1 == 2 "{CLEAR}"\n')
    with pytest.raises(SystemExit):
        cli.main(["batch", str(pipeline)])
    out = capsys.readouterr().out
    assert CLEAR not in out and "\\x1b[2J" in out


HOSTILE_NAMES = ["fake\n  ✓  PASS  other.png  (expected PASS).png", "bidi\u202egnp.png",
                 "iso\u2066late\u2069.png", "zero\u200bwidth.png", "sep\u2028arator.png",
                 "par\u2029agraph.png", "joiner\u2060x.png", "bom\ufeffx.png"]
HIDDEN = ("fake\n", "\u202e", "\u2066", "\u2069", "\u200b", "\u2028", "\u2029", "\u2060", "\ufeff")


def test_invisible_characters_are_written_out():
    assert escape_controls("a\u202eb\u2066c\u200bd\u2028e\ufeff") == \
        "a\\u202eb\\u2066c\\u200bd\\u2028e\\ufeff"


def test_a_name_can_be_kept_to_one_line():
    assert escape_name("one\ntwo\tthree") == "one\\x0atwo\tthree"
    assert escape_controls("one\ntwo") == "one\ntwo"


@pytest.fixture
def hostile_dataset(tmp_path):
    from inspection_data import make_bars
    data = make_bars(tmp_path / "d", good=(60,), bad=())
    source = next((data / "pass").iterdir())
    for name in HOSTILE_NAMES:
        write_named(data / "pass" / name, source.read_bytes())
    return data


def test_hostile_file_names_cannot_forge_report_lines(hostile_dataset, tmp_path, capsys):
    from inspection_data import LENIENT_PIPELINE, write_pipeline

    from pixlang.testing import format_timing
    from pixlang.testing.progress import Progress
    pipeline = write_pipeline(tmp_path, LENIENT_PIPELINE)
    seen = []
    result = run_dataset(pipeline, hostile_dataset, on_image=lambda *args: seen.append(args))
    out = io.StringIO()
    progress = Progress(out, live=False, every=1)
    for done, total, image in seen:
        progress.update(done, total, image)
    text = format_console(result) + format_timing(result) + out.getvalue()
    assert not [bad for bad in HIDDEN if bad in text]
    verdict_lines = [ln for ln in format_console(result).splitlines() if ln[:3] in ("  ✓", "  ✗")]
    assert len(verdict_lines) == len(result.images)
    assert "fake\\x0a" in text
