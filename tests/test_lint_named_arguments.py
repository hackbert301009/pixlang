"""The linter reads named arguments like positional ones and checks their names."""
from pixlang.commands import registry
from pixlang.linter import Linter, Severity
from pixlang.parser import parse

HEAD = 'LOAD "a.png"\nSAVE "o.png"\n'


def lint(source, code=None):
    found = Linter(registry).lint(parse(HEAD + source))
    return [d for d in found if code is None or d.code == code]


def test_unknown_name_is_an_error_at_the_name_with_a_suggestion():
    (diag,) = lint("THRESHOLD 100 mdoe=inv\n", "PX017")
    assert diag.severity is Severity.ERROR
    assert (diag.line, diag.col) == (3, 15)
    assert "[THRESHOLD] unknown argument 'mdoe'" in diag.message
    assert "Did you mean: mode?" in diag.message
    assert "Usage: THRESHOLD" in diag.message and "\n" not in diag.message


def test_name_given_positionally_too_is_an_error():
    (diag,) = lint("THRESHOLD 100 value=3\n", "PX017")
    assert "already given as positional argument 1" in diag.message
    assert diag.col == 15


def test_missing_required_parameter_is_an_error_on_the_command():
    (diag,) = lint("RESIZE height=3\n", "PX017")
    assert "missing required argument 'width'" in diag.message
    assert (diag.line, diag.col) == (3, 1)


def test_correct_names_are_clean():
    assert lint("CALIPER 0 0 50 20 polarity=dark_to_bright min_edges=0\n"
                "IF $cal_n > 0\n  PRINT_INFO\nENDIF\n", "PX017") == []


def test_func_names_are_checked_against_its_parameters():
    source = "FUNC GRID(cols, rows)\n  PRINT_INFO\nENDFUNC\nGRID cols=2 row=3\n"
    (diag,) = lint(source, "PX017")
    assert "[GRID] unknown argument 'row'" in diag.message
    assert "Did you mean: rows?" in diag.message


def test_unknown_command_still_reports_only_px011():
    found = lint("TRESHOLD 100 mode=inv\n")
    assert [d.code for d in found if d.code in ("PX011", "PX017")] == ["PX011"]


def test_variable_used_in_a_named_value_must_be_defined():
    (diag,) = lint("RESIZE width=$nope height=3\n", "PX005")
    assert "'$nope'" in diag.message


def test_variable_defined_by_a_command_through_a_named_prefix():
    assert lint("STATS prefix=hole\nASSERT $hole_mean > 0\n", "PX005") == []


def test_named_prefix_does_not_define_the_default_names():
    (diag,) = lint("STATS prefix=hole\nASSERT $img_mean > 0\n", "PX005")
    assert "img_mean" in diag.message


def test_checkpoint_named_in_overlay_must_exist():
    (diag,) = lint("OVERLAY name=snap\n", "PX004")
    assert "checkpoint 'snap'" in diag.message


def test_checkpoint_created_before_overlay_is_found_by_name():
    assert lint("CHECKPOINT name=snap\nOVERLAY name=snap alpha=0.5\n", "PX004") == []


def test_repeated_command_with_the_same_names_is_flagged():
    assert len(lint("BLUR ksize=3\nBLUR ksize=3\n", "PX006")) == 1
    assert lint("BLUR ksize=3\nBLUR ksize=5\n", "PX006") == []


def test_named_zero_min_edges_without_reading_cal_n_warns():
    (diag,) = lint("CALIPER 0 0 50 20 min_edges=0\nASSERT $cal_dist < 6.1\n", "PX016")
    assert "cal_n" in diag.message and diag.line == 3


def test_named_zero_min_edges_with_cal_n_tested_is_fine():
    assert lint("CALIPER 0 0 50 20 min_edges=0\nIF $cal_n == 2\n  PRINT_INFO\nENDIF\n",
                "PX016") == []


def test_named_nonzero_min_edges_is_fine():
    assert lint("CALIPER 0 0 50 20 min_edges=1\nASSERT $cal_dist < 6.1\n", "PX016") == []
