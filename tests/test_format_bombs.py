"""Format specs and output templates cannot be used to allocate gigabytes or read attributes."""
import time
import tracemalloc

import cv2
import numpy as np
import pytest

from pixlang import cli
from pixlang.commands import registry
from pixlang.commands.templates import (
    MAX_FORMAT_FIELD,
    MAX_TEMPLATE_CHARS,
    TemplateError,
    render_template,
)
from pixlang.executor import Executor
from pixlang.executor.reports import ReportError, write_reports
from pixlang.executor.results import RunReport, Verdict
from pixlang.parser import PixRuntimeError, parse

LIMIT_BYTES = 50 * 1024 * 1024


def measured(fn):
    tracemalloc.start()
    started = time.perf_counter()
    try:
        return fn()
    finally:
        elapsed = time.perf_counter() - started
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        assert elapsed < 1.0 and peak < LIMIT_BYTES, (elapsed, peak)


def run(source):
    ex = Executor(registry=registry)
    ex.run(parse(source))
    return ex


@pytest.mark.parametrize("spec", [">400000000d", ">1001d", ".1001f", "99999999d"])
def test_check_message_with_an_oversized_spec_fails_fast(spec):
    source = f'SET x 5\nCHECK 1 == 2 "v=$x:{spec}"\n'

    def attempt():
        with pytest.raises(PixRuntimeError) as err:
            run(source)
        return str(err.value)
    message = measured(attempt)
    assert str(MAX_FORMAT_FIELD) in message and "limit" in message


def test_assert_message_is_capped_the_same_way():
    with pytest.raises(PixRuntimeError, match="limit"):
        run('SET x 5\nASSERT 1 == 2 "v=$x:>400000000d"\n')


def test_a_spec_at_the_limit_still_works():
    ex = run('SET x 5\nCHECK 1 == 2 "v=$x:>1000d"\n')
    assert ex.results[0].message == "v=" + "5".rjust(1000)


def test_the_result_length_is_capped():
    big = "a" * (MAX_TEMPLATE_CHARS // 2 + 1)
    with pytest.raises(TemplateError, match="65,536"):
        render_template("{a}{b}", {"a": big, "b": big})


@pytest.mark.parametrize("template", ["{stem.__class__}", "{x[0]}", "{stem.__class__.__mro__}",
                                      "{stem!r:>2000d}"])
def test_attribute_and_index_access_are_refused(template):
    with pytest.raises(TemplateError):
        render_template(template, {"stem": "abc", "x": "xyz"})


def test_plain_fields_and_specs_still_work():
    assert render_template("{stem}_{index1:03d}{ext}", {"stem": "a", "index1": 7, "ext": ".png"}) == "a_007.png"
    assert render_template("{stem!r}", {"stem": "a"}) == "'a'"


def test_a_nested_spec_cannot_bypass_the_cap():
    with pytest.raises(TemplateError, match="limit"):
        render_template("{n:>{w}d}", {"n": 1, "w": 400000000})


def test_report_templates_use_the_same_formatter(tmp_path):
    report = RunReport(pipeline="p.pxl", input="in/a.png", verdict=Verdict.PASS,
                       duration_ms=1.0, results=())
    with pytest.raises(ReportError):
        write_reports([str(tmp_path / "{stem.__class__}.json")], [report])
    with pytest.raises(ReportError):
        write_reports([str(tmp_path / "{index:>400000000d}.json")], [report])


def test_save_each_uses_the_same_formatter(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cv2.imwrite(str(tmp_path / "a.png"), np.zeros((4, 4), np.uint8))
    pipeline = tmp_path / "p.pxl"
    pipeline.write_text('LOAD_GLOB "a.png"\nSAVE_EACH "out/{stem.__class__}.png"\n')
    with pytest.raises(SystemExit) as stop:
        cli.main(["batch", str(pipeline)])
    assert stop.value.code == 2
    assert not (tmp_path / "out").exists()
