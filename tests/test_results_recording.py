"""MEASURE, CHECK, VERDICT and ASSERT as recorded by the executor."""
import dataclasses

import cv2
import numpy as np
import pytest
from helpers import pxl_path

from pixlang.commands import registry
from pixlang.executor import Check, Executor, Measurement, Verdict
from pixlang.parser import PixAssertionError, PixRuntimeError, parse


def run(source, path=None):
    ex = Executor(registry=registry, pipeline_path=path)
    ex.run(parse(source, filename=str(path) if path else None))
    return ex


def run_failing(source, error):
    ex = Executor(registry=registry)
    with pytest.raises(error):
        ex.run(parse(source))
    return ex


def test_measure_records_value_unit_and_line_and_sets_the_variable():
    ex = run("SET px 150\nMEASURE width_mm ($px * 0.1) mm\nSET twice ($width_mm * 2)\n")
    (m,) = ex.results
    assert m == Measurement("width_mm", 15.0, "mm", 2, None)
    assert ex.context["vars"]["twice"] == 30.0


def test_measure_without_unit_has_an_empty_unit():
    assert run("MEASURE n 3").results[0].unit == ""


def test_measure_reads_image_subjects(tmp_path):
    cv2.imwrite(str(tmp_path / "a.png"), np.zeros((6, 9), np.uint8))
    ex = run(f'LOAD "{pxl_path(tmp_path / "a.png")}"\nMEASURE w width px\nMEASURE h height px')
    assert [(m.name, m.value) for m in ex.results] == [("w", 9), ("h", 6)]


def test_measure_rejects_a_buffer_with_a_clear_error():
    ex = run_failing("ALLOC b 4 4\nMEASURE m b", PixRuntimeError)
    assert ex.verdict is Verdict.ERROR
    assert "[MEASURE] m must be a single value" in str(ex.error)


def test_failed_check_does_not_stop_the_run_and_every_check_is_kept():
    ex = run('SET w 16\nCHECK 14.75 <= $w <= 15.25 "width $w:.2f out of tolerance"\n'
             'CHECK $w > 0\nMEASURE after 1\n')
    first, second, after = ex.results
    assert not first.passed and first.message == "width 16.00 out of tolerance"
    assert first.operands == (14.75, 16, 15.25)
    assert second.passed and second.message is None
    assert after.name == "after"
    assert ex.verdict is Verdict.FAIL


def test_passing_check_keeps_its_text_and_no_message():
    ex = run('SET w 15\nCHECK 14 <= $w <= 16 "too far"')
    (check,) = ex.results
    assert check == Check("14 <= $w <= 16", True, None, (14, 15, 16), 2, None)
    assert ex.verdict is Verdict.PASS


def test_check_without_message_fails_with_no_message():
    (check,) = run("CHECK 1 == 2").results
    assert not check.passed and check.message is None and check.operands == (1, 2)


def test_non_comparison_condition_has_no_operands():
    (check,) = run("SET ok false\nCHECK $ok").results
    assert not check.passed and check.operands == ()


def test_check_reads_image_subjects_like_assert(tmp_path):
    cv2.imwrite(str(tmp_path / "a.png"), np.zeros((6, 9), np.uint8))
    ex = run(f'LOAD "{pxl_path(tmp_path / "a.png")}"\nCHECK width == 9\nCHECK height == 7')
    assert [c.passed for c in ex.results] == [True, False]
    assert ex.results[1].operands == (6, 7)


def test_runtime_error_inside_a_check_is_an_error_not_a_failed_check():
    ex = run_failing("CHECK $missing > 1", PixRuntimeError)
    assert ex.results == ()
    assert ex.verdict is Verdict.ERROR


def test_unknown_check_subject_names_check_not_assert():
    ex = run_failing("CHECK nothing == 1", PixRuntimeError)
    assert "[CHECK] Unknown subject 'nothing'" in str(ex.error)


def test_failed_assert_stops_the_run_and_is_recorded_as_a_failed_check():
    ex = run_failing('MEASURE a 1\nASSERT 2 == 3 "precondition $a"\nMEASURE b 2',
                     PixAssertionError)
    assert [r.name if isinstance(r, Measurement) else r.text for r in ex.results] == \
        ["a", "2 == 3"]
    failed = ex.results[1]
    assert not failed.passed and failed.message == "precondition 1"
    assert failed.operands == (2, 3) and failed.line == 2
    assert ex.verdict is Verdict.FAIL
    assert ex.error is None


def test_failed_assert_without_message_records_what_was_compared():
    ex = run_failing("ASSERT 2 == 3", PixAssertionError)
    assert "2 == 3" in ex.results[0].message and "but got 2" in ex.results[0].message


def test_passing_assert_leaves_no_record():
    assert run("ASSERT 1 == 1").results == ()


def test_verdict_pass_when_nothing_failed():
    assert run("VERDICT").verdict is Verdict.PASS
    assert run("").verdict is Verdict.PASS


def test_verdict_fail_rejects_from_logic_and_continues():
    ex = run('SET n 3\nIF $n > 2\n  VERDICT FAIL "too many ($n)"\nENDIF\nMEASURE after 1')
    reject, after = ex.results
    assert (reject.passed, reject.text, reject.message) == (False, "VERDICT FAIL", "too many (3)")
    assert after.name == "after" and ex.verdict is Verdict.FAIL


def test_runtime_error_is_error_even_after_a_failed_check():
    ex = run_failing("CHECK 1 == 2\nSET x ($y + 1)", PixRuntimeError)
    assert ex.verdict is Verdict.ERROR
    assert len(ex.results) == 1


def test_func_calls_record_into_the_same_list():
    ex = run("FUNC gauge(v)\n  MEASURE reading $v mm\n  CHECK $v < 5\n  RETURN $v\nENDFUNC\n"
             "SET a gauge(3)\nSET b gauge(7)\n")
    assert [(r.line, getattr(r, "name", None) or r.passed) for r in ex.results] == \
        [(2, "reading"), (3, True), (2, "reading"), (3, False)]


def test_imported_module_records_its_own_file_and_line(tmp_path):
    lib = tmp_path / "lib.pxl"
    lib.write_text('EXPORT FUNC gauge(v)\n  MEASURE reading $v\n  RETURN $v\nENDFUNC\n')
    main = tmp_path / "main.pxl"
    ex = run('IMPORT "lib.pxl" AS lib\nSET r lib.gauge(4)\n', path=main)
    (m,) = ex.results
    assert (m.name, m.line) == ("reading", 2)
    assert m.file is not None and m.file.endswith("lib.pxl")


def test_results_are_an_immutable_snapshot():
    ex = run("MEASURE a 1")
    snapshot = ex.results
    ex.context["results"].append(Measurement("b", 2, "", 1))
    assert len(snapshot) == 1 and len(ex.results) == 2
    with pytest.raises(dataclasses.FrozenInstanceError):
        snapshot[0].value = 5


def test_report_summarises_the_run():
    ex = run("MEASURE a 1 mm\nCHECK 1 == 2")
    report = ex.report(input_path="part.png")
    assert (report.verdict, report.input, report.error) == (Verdict.FAIL, "part.png", None)
    assert [m.name for m in report.measurements] == ["a"]
    assert len(report.failed_checks) == 1 and report.duration_ms >= 0


def test_report_of_a_failed_run_carries_the_error_text():
    ex = run_failing("SET x ($y + 1)", PixRuntimeError)
    report = ex.report()
    assert report.verdict is Verdict.ERROR and "Undefined variable" in report.error
