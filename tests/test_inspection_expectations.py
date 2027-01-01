"""Pinning measurements per image: absolute and relative tolerance, globs, bad files."""
import pytest
from inspection_data import BAR_PIPELINE, make_bars

from pixlang.testing import ExpectationError, run_dataset
from pixlang.testing.expectations import load_expectations
from pixlang.testing.results import KIND_MEASURE, KIND_UNKNOWN_MEASURE


@pytest.fixture
def bars(tmp_path):
    return make_bars(tmp_path / "bars", good=(60, 61), bad=(48,))


def expect_file(tmp_path, *rows):
    path = tmp_path / "expect.csv"
    path.write_text("input,measure,expected,tol\n" + "".join(row + "\n" for row in rows))
    return path


def kinds(result, name):
    return [m.kind for i in result.images if i.sample.name == name for m in i.mismatches]


def test_values_within_absolute_tolerance_pass(bars, tmp_path):
    expect = expect_file(tmp_path, "bar_00_w60.png,width_px,60,0", "bar_01_w61.png,width_px,60,1")
    assert run_dataset(BAR_PIPELINE, bars, expect=expect).ok


def test_deviation_reports_actual_expected_and_limits(bars, tmp_path):
    expect = expect_file(tmp_path, "bar_01_w61.png,width_px,60,0.5")
    result = run_dataset(BAR_PIPELINE, bars, expect=expect)
    image = next(i for i in result.images if i.sample.name == "bar_01_w61.png")
    assert [m.kind for m in image.mismatches] == [KIND_MEASURE]
    message = image.mismatches[0].message
    assert "width_px is 61" in message and "expected 60 ± 0.5" in message
    assert "59.5 .. 60.5" in message
    assert result.exit_code == 1


def test_relative_tolerance_is_a_percentage_of_the_expected_value(bars, tmp_path):
    ok = run_dataset(BAR_PIPELINE, bars, expect=expect_file(tmp_path, "bar_01_w61.png,width_px,60,2%"))
    assert ok.ok
    bad = run_dataset(BAR_PIPELINE, bars, expect=expect_file(tmp_path, "bar_01_w61.png,width_px,60,1%"))
    assert kinds(bad, "bar_01_w61.png") == [KIND_MEASURE]
    assert "± 1%" in bad.images[1].mismatches[0].message


def test_glob_and_folder_paths_select_images(bars, tmp_path):
    expect = expect_file(tmp_path, "pass/*,width_px,60,1", "fail/bar_00_w48.png,width_px,48,0")
    assert run_dataset(BAR_PIPELINE, bars, expect=expect).ok


def test_unknown_measure_is_an_error_not_a_skip(bars, tmp_path):
    expect = expect_file(tmp_path, "pass/*,width_mm,60,1")
    result = run_dataset(BAR_PIPELINE, bars, expect=expect)
    assert kinds(result, "bar_00_w60.png") == [KIND_UNKNOWN_MEASURE]
    assert "recorded: width_px" in result.images[0].mismatches[0].message
    assert result.exit_code == 2


def test_pattern_matching_no_image_is_refused(bars, tmp_path):
    with pytest.raises(ExpectationError, match="expect.csv:2.*matches no image"):
        run_dataset(BAR_PIPELINE, bars, expect=expect_file(tmp_path, "typo.png,width_px,60,1"))


@pytest.mark.parametrize("rows, message", [
    (["a.png,w,sixty,1"], "expected must be a number"),
    (["a.png,w,60,5 percent"], "tol must be a number or a percentage"),
    (["a.png,w,60,-1"], "not negative"),
    ([",w,60,1"], "empty 'input'"),
])
def test_malformed_rows_name_file_and_line(tmp_path, bars, rows, message):
    with pytest.raises(ExpectationError, match=message):
        run_dataset(BAR_PIPELINE, bars, expect=expect_file(tmp_path, *rows))


def test_missing_column_and_missing_file_are_refused(tmp_path, bars):
    wrong = tmp_path / "wrong.csv"
    wrong.write_text("input,measure,value\na.png,w,1\n")
    with pytest.raises(ExpectationError, match="missing column.*expected, tol"):
        run_dataset(BAR_PIPELINE, bars, expect=wrong)
    with pytest.raises(ExpectationError, match="Cannot read"):
        run_dataset(BAR_PIPELINE, bars, expect=tmp_path / "nope.csv")


def test_an_empty_tolerance_means_exact(bars, tmp_path):
    expect = expect_file(tmp_path, "bar_01_w61.png,width_px,60,")
    assert kinds(run_dataset(BAR_PIPELINE, bars, expect=expect), "bar_01_w61.png") == [KIND_MEASURE]


def test_a_field_over_the_csv_limit_is_an_expectation_error(tmp_path):
    path = tmp_path / "e.csv"
    path.write_text("input,measure,expected,tol\n" + "a" * 200_000 + ",w,1,0\n")
    with pytest.raises(ExpectationError, match="not a valid CSV file"):
        load_expectations(path)


def test_a_file_that_is_not_utf8_is_an_expectation_error(tmp_path):
    path = tmp_path / "e.csv"
    path.write_bytes(b"input,measure,expected,tol\n\xff\xfe,w,1,0\n")
    with pytest.raises(ExpectationError, match="not UTF-8"):
        load_expectations(path)



@pytest.mark.parametrize("separator", ["\u2028", "\x0b", "\x0c", "\x85"])
def test_a_unicode_line_separator_inside_a_quoted_name_does_not_split_the_row(tmp_path, separator):
    path = tmp_path / "expect.csv"
    name = f"a{separator}b.png"
    path.write_text(f'input,measure,expected,tol\n"{name}",width_px,60,1\n', encoding="utf-8")
    (row,) = load_expectations(path)
    assert row.measure == "width_px" and row.expected == 60
    assert separator in row.pattern


def test_a_quoted_name_may_hold_a_newline(tmp_path):
    path = tmp_path / "expect.csv"
    path.write_bytes(b'input,measure,expected,tol\n"a\nb.png",width_px,60,1\n')
    (row,) = load_expectations(path)
    assert row.pattern == "a\nb.png"
