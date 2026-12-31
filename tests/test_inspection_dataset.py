"""Running a pipeline over a pass/ and fail/ folder: confusion counts, false accepts, exit codes."""
import pytest
from helpers import symlink
from inspection_data import BAR_PIPELINE, LENIENT_PIPELINE, make_bars, write_pipeline

from pixlang.executor.results import Verdict
from pixlang.testing import DatasetError, Outcome, assert_inspection, format_console, run_dataset
from pixlang.testing.results import KIND_NO_CHECKS


@pytest.fixture
def bars(tmp_path):
    return make_bars(tmp_path / "bars")


def test_every_image_in_the_right_folder_matches(bars):
    result = run_dataset(BAR_PIPELINE, bars)
    assert result.ok and result.exit_code == 0
    assert result.summary["images"] == 9
    assert result.summary["true_accepts"] == 5 and result.summary["true_rejects"] == 4
    assert result.summary["pass_rate"] == 1.0
    assert all(image.matched for image in result.images)


def test_images_are_labelled_by_folder_and_other_files_are_ignored(tmp_path):
    root = make_bars(tmp_path / "bars", good=(60,), bad=(48,))
    (root / "pass" / "notes.txt").write_text("not an image")
    (root / "fail" / "bar.PNG").write_bytes((next((root / "fail").glob("*.png"))).read_bytes())
    result = run_dataset(BAR_PIPELINE, root)
    assert [(i.sample.label, i.sample.expected) for i in result.images] == [
        ("pass/bar_00_w60.png", Verdict.PASS),
        ("fail/bar.PNG", Verdict.FAIL),
        ("fail/bar_00_w48.png", Verdict.FAIL),
    ]


def test_lenient_pipeline_reports_false_accepts_and_exits_one(tmp_path):
    bars = make_bars(tmp_path / "bars")
    pipeline = write_pipeline(tmp_path, LENIENT_PIPELINE)
    result = run_dataset(pipeline, bars)
    accepted = [i for i in result.images if i.outcome is Outcome.FALSE_ACCEPT]
    assert {i.sample.name for i in accepted} == {"bar_00_w48.png", "bar_01_w52.png",
                                                 "bar_02_w68.png", "bar_03_w72.png"}
    assert result.summary["false_accepts"] == 4 and result.summary["false_rejects"] == 0
    assert result.exit_code == 1
    assert "too lenient" in accepted[0].mismatches[0].message


def test_false_accepts_are_listed_first_and_in_red(tmp_path):
    from pixlang._style import Style
    bars = make_bars(tmp_path / "bars", good=(60,), bad=(52,))
    result = run_dataset(write_pipeline(tmp_path, LENIENT_PIPELINE), bars)
    style = Style()
    style.enabled = True
    text = format_console(result, style)
    first = text.splitlines()[0]
    assert "fail/bar_00_w52.png" in first and "FALSE ACCEPT" in first
    assert "\033[91m" in first
    assert "1 false accept" in text


def test_false_reject_names_the_failed_check(tmp_path):
    bars = make_bars(tmp_path / "bars", good=(60,), bad=(48,))
    strict = LENIENT_PIPELINE.replace("40 <= $width_px <= 90", "62 <= $width_px <= 90")
    result = run_dataset(write_pipeline(tmp_path, strict), bars)
    rejected = [i for i in result.images if i.outcome is Outcome.FALSE_REJECT]
    assert [i.sample.name for i in rejected] == ["bar_00_w60.png"]
    assert "width 60 px is out of tolerance" in rejected[0].mismatches[0].message
    assert result.exit_code == 1


def test_a_pipeline_that_cannot_run_is_an_error_not_a_mismatch(tmp_path):
    bars = make_bars(tmp_path / "bars", good=(60,), bad=(48,))
    broken = write_pipeline(tmp_path, "LOAD $input\nASSERT $undefined > 1\n")
    result = run_dataset(broken, bars)
    assert result.summary["errors"] == 2
    assert result.count(Outcome.ERROR) == 2
    assert result.exit_code == 2


def test_failed_assert_counts_as_a_rejection(tmp_path):
    bars = make_bars(tmp_path / "bars", good=(60,), bad=(48,))
    pipeline = write_pipeline(tmp_path, 'LOAD $input\nASSERT width == 160 "wrong size"\n'
                                        'ASSERT height == 1 "wrong height"\n')
    result = run_dataset(pipeline, bars)
    assert {i.sample.expected: i.verdict for i in result.images} == {
        Verdict.PASS: Verdict.FAIL, Verdict.FAIL: Verdict.FAIL}
    assert result.exit_code == 1


def test_input_variable_name_is_configurable(tmp_path):
    bars = make_bars(tmp_path / "bars", good=(60,), bad=(48,))
    pipeline = write_pipeline(tmp_path, LENIENT_PIPELINE.replace("$input", "$part"))
    assert run_dataset(pipeline, bars, input_var="part").summary["errors"] == 0
    assert run_dataset(pipeline, bars).summary["errors"] == 2


def test_extra_variables_reach_the_pipeline(tmp_path):
    bars = make_bars(tmp_path / "bars", good=(60,), bad=(48,))
    pipeline = write_pipeline(tmp_path, LENIENT_PIPELINE.replace("<= 90", "<= $max_width"))
    result = run_dataset(pipeline, bars, variables={"max_width": 55})
    assert result.summary["false_accepts"] == 1 and result.summary["false_rejects"] == 1


@pytest.mark.parametrize("make", ["missing", "no_fail", "empty"])
def test_unusable_datasets_are_refused(tmp_path, make):
    root = tmp_path / "data"
    if make == "no_fail":
        (root / "pass").mkdir(parents=True)
    if make == "empty":
        (root / "pass").mkdir(parents=True)
        (root / "fail").mkdir()
    with pytest.raises(DatasetError):
        run_dataset(BAR_PIPELINE, root)


def test_folder_without_images_names_what_to_create(tmp_path):
    (tmp_path / "data" / "pass").mkdir(parents=True)
    with pytest.raises(DatasetError, match="fail/"):
        run_dataset(BAR_PIPELINE, tmp_path / "data")


def test_results_do_not_depend_on_the_working_directory(bars, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert run_dataset(BAR_PIPELINE, bars).ok


def test_assert_inspection_passes_and_raises_with_the_report(tmp_path):
    bars = make_bars(tmp_path / "bars")
    assert_inspection(BAR_PIPELINE, bars)
    with pytest.raises(AssertionError, match="FALSE ACCEPT"):
        assert_inspection(write_pipeline(tmp_path, LENIENT_PIPELINE), bars)


def test_unreadable_image_is_an_error(tmp_path):
    bars = make_bars(tmp_path / "bars", good=(60,), bad=(48,))
    (bars / "pass" / "broken.png").write_bytes(b"not a png")
    result = run_dataset(BAR_PIPELINE, bars)
    broken = next(i for i in result.images if i.sample.name == "broken.png")
    assert broken.outcome is Outcome.ERROR and result.exit_code == 2


def test_the_measures_of_a_run_are_kept(bars):
    result = run_dataset(BAR_PIPELINE, bars)
    widths = {i.sample.name: i.measures["width_px"] for i in result.images}
    assert widths["bar_00_w48.png"] == 48 and widths["bar_03_w72.png"] == 72


def link_into(bars, target, name):
    link = bars / "pass" / name
    symlink(target, link)
    return link


def test_a_symlinked_sample_keeps_the_name_it_has_in_the_dataset(tmp_path):
    bars = make_bars(tmp_path / "bars", good=(60,), bad=())
    link_into(bars, bars / "pass" / "bar_00_w60.png", "alias.png")
    result = run_dataset(BAR_PIPELINE, bars)
    assert [i.sample.label for i in result.images] == ["pass/alias.png", "pass/bar_00_w60.png"]


def test_a_symlink_leaving_the_dataset_is_an_error_unless_allowed(tmp_path):
    bars = make_bars(tmp_path / "bars", good=(60,), bad=())
    outside = make_bars(tmp_path / "other", good=(62,), bad=())
    link_into(bars, outside / "pass" / "bar_00_w62.png", "alias.png")
    with pytest.raises(DatasetError, match="alias.png.*outside the dataset.*--follow-symlinks"):
        run_dataset(BAR_PIPELINE, bars)
    result = run_dataset(BAR_PIPELINE, bars, follow_symlinks=True)
    assert [i.sample.label for i in result.images] == ["pass/alias.png", "pass/bar_00_w60.png"]


def test_cli_follow_symlinks_flag(tmp_path, capsys):
    from pixlang.cli import main
    bars = make_bars(tmp_path / "bars", good=(60,), bad=())
    outside = make_bars(tmp_path / "other", good=(62,), bad=())
    link_into(bars, outside / "pass" / "bar_00_w62.png", "alias.png")
    with pytest.raises(SystemExit) as refused:
        main(["test", str(BAR_PIPELINE), "--dataset", str(bars)])
    assert refused.value.code == 2
    assert main(["test", str(BAR_PIPELINE), "--dataset", str(bars), "--follow-symlinks"]) is None


def test_an_image_whose_run_evaluated_no_check_is_a_mismatch(bars, tmp_path):
    pipeline = write_pipeline(tmp_path, "LOAD $input\nIF 0 == 1\n  CHECK 1 == 1\nENDIF\n")
    result = run_dataset(pipeline, bars)
    assert result.exit_code == 1
    accepted = [i for i in result.images if i.verdict is Verdict.PASS]
    assert accepted and all(KIND_NO_CHECKS in [m.kind for m in i.mismatches] for i in accepted)
    assert not any(m.kind == KIND_NO_CHECKS for i in result.images
                   if i.verdict is not Verdict.PASS for m in i.mismatches)
    allowed = run_dataset(pipeline, bars, allow_no_checks=True)
    assert not any(m.kind == KIND_NO_CHECKS for i in allowed.images for m in i.mismatches)
