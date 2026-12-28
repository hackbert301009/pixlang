"""Golden images: match, mismatch, tolerance, update, artifacts, refused formats."""
import cv2
import numpy as np
import pytest
from inspection_data import BAR_PIPELINE, make_bars, write_pipeline

from pixlang.testing import DatasetError, run_dataset
from pixlang.testing.results import KIND_GOLDEN

FINAL_MASK = """LOAD $input
BLUR 3
THRESHOLD_OTSU
"""


@pytest.fixture
def bars(tmp_path):
    return make_bars(tmp_path / "bars", good=(60, 62), bad=())


@pytest.fixture
def pipeline(tmp_path):
    return write_pipeline(tmp_path, FINAL_MASK)


def messages(result):
    return [m.message for i in result.images for m in i.mismatches if m.kind == KIND_GOLDEN]


def test_update_writes_a_png_per_image_and_then_matches(bars, pipeline, tmp_path):
    golden = tmp_path / "golden"
    created = run_dataset(pipeline, bars, golden=golden, update_golden=True, allow_no_checks=True)
    assert sorted(p.relative_to(golden).as_posix() for p in golden.rglob("*.png")) == [
        "pass/bar_00_w60.png", "pass/bar_01_w62.png"]
    assert len(created.golden_written) == 2 and created.ok
    again = run_dataset(pipeline, bars, golden=golden, allow_no_checks=True)
    assert again.ok and {i.golden for i in again.images} == {"matched"}


def test_second_update_of_unchanged_output_writes_nothing(bars, pipeline, tmp_path):
    golden = tmp_path / "golden"
    run_dataset(pipeline, bars, golden=golden, update_golden=True, allow_no_checks=True)
    again = run_dataset(pipeline, bars, golden=golden, update_golden=True, allow_no_checks=True)
    assert again.golden_written == () and {i.golden for i in again.images} == {"unchanged"}


def test_update_overwrites_a_stale_golden(bars, pipeline, tmp_path):
    golden = tmp_path / "golden"
    run_dataset(pipeline, bars, golden=golden, update_golden=True, allow_no_checks=True)
    stale = golden / "pass" / "bar_00_w60.png"
    cv2.imwrite(str(stale), np.zeros((120, 160), np.uint8))
    result = run_dataset(pipeline, bars, golden=golden, update_golden=True, allow_no_checks=True)
    assert result.golden_written == (str(stale),)
    assert run_dataset(pipeline, bars, golden=golden, allow_no_checks=True).ok


def test_missing_golden_fails_and_says_how_to_create_it(bars, pipeline, tmp_path):
    result = run_dataset(pipeline, bars, golden=tmp_path / "golden", allow_no_checks=True)
    assert result.exit_code == 1
    assert all("--update-golden" in m for m in messages(result))


def test_changed_output_fails_with_the_size_of_the_difference(bars, tmp_path):
    golden = tmp_path / "golden"
    run_dataset(write_pipeline(tmp_path, FINAL_MASK), bars, golden=golden, update_golden=True, allow_no_checks=True)
    shifted = write_pipeline(tmp_path, FINAL_MASK + "INVERT\n", "other.pxl")
    result = run_dataset(shifted, bars, golden=golden, allow_no_checks=True)
    assert result.exit_code == 1
    assert any("largest difference 255" in m and "differ by more than 0" in m
               for m in messages(result))


def test_tolerances_allow_small_and_few_differences(bars, tmp_path):
    golden = tmp_path / "golden"
    base = write_pipeline(tmp_path, "LOAD $input\n")
    run_dataset(base, bars, golden=golden, update_golden=True, allow_no_checks=True)
    brighter = write_pipeline(tmp_path, "LOAD $input\nCONVERT_SCALE 1 3\n", "bright.pxl")
    assert run_dataset(brighter, bars, golden=golden, allow_no_checks=True).exit_code == 1
    assert run_dataset(brighter, bars, golden=golden, max_diff=3, allow_no_checks=True).ok
    assert run_dataset(brighter, bars, golden=golden, max_diff=2, max_changed_pct=100, allow_no_checks=True).ok
    assert run_dataset(brighter, bars, golden=golden, max_diff=2, max_changed_pct=50, allow_no_checks=True).exit_code == 1


def test_shape_and_depth_mismatches_are_named(bars, tmp_path):
    golden = tmp_path / "golden"
    run_dataset(write_pipeline(tmp_path, "LOAD $input\n"), bars, golden=golden, update_golden=True, allow_no_checks=True)
    smaller = run_dataset(write_pipeline(tmp_path, "LOAD $input\nRESIZE 80 60\n", "s.pxl"),
                          bars, golden=golden)
    assert any("shape (60, 80)" in m and "(120, 160)" in m for m in messages(smaller))
    deeper = run_dataset(write_pipeline(tmp_path, "LOAD $input\nCONVERT_DEPTH u16\n", "d.pxl"),
                         bars, golden=golden)
    assert any("uint16" in m and "uint8" in m for m in messages(deeper))


def test_failure_writes_actual_expected_and_amplified_diff(bars, tmp_path):
    golden, artifacts = tmp_path / "golden", tmp_path / "artifacts"
    run_dataset(write_pipeline(tmp_path, "LOAD $input\n"), bars, golden=golden, update_golden=True, allow_no_checks=True)
    dim = write_pipeline(tmp_path, "LOAD $input\nCONVERT_SCALE 1 2\n", "dim.pxl")
    run_dataset(dim, bars, golden=golden, artifacts=artifacts, allow_no_checks=True)
    files = sorted(p.relative_to(artifacts).as_posix() for p in artifacts.rglob("*.png"))
    assert "pass/bar_00_w60.diff.png" in files
    assert {f.split(".")[-2] for f in files} == {"actual", "expected", "diff"}
    diff = cv2.imread(str(artifacts / "pass" / "bar_00_w60.diff.png"), cv2.IMREAD_UNCHANGED)
    assert diff.max() == 255                    # a difference of 2 levels is made visible


def test_matching_images_leave_no_artifacts(bars, pipeline, tmp_path):
    golden, artifacts = tmp_path / "golden", tmp_path / "artifacts"
    run_dataset(pipeline, bars, golden=golden, update_golden=True, allow_no_checks=True)
    run_dataset(pipeline, bars, golden=golden, artifacts=artifacts, allow_no_checks=True)
    assert not artifacts.exists()


def test_float_results_cannot_become_golden_images(bars, tmp_path):
    floaty = write_pipeline(tmp_path, "LOAD $input\nCONVERT_DEPTH f32\n")
    result = run_dataset(floaty, bars, golden=tmp_path / "golden", update_golden=True, allow_no_checks=True)
    assert any("CONVERT_DEPTH u8" in m for m in messages(result))
    assert not (tmp_path / "golden").exists()


def test_golden_composes_with_the_verdict(tmp_path):
    bars = make_bars(tmp_path / "bars", good=(60,), bad=(48,))
    golden = tmp_path / "golden"
    run_dataset(BAR_PIPELINE, bars, golden=golden, update_golden=True, allow_no_checks=True)
    result = run_dataset(BAR_PIPELINE, bars, golden=golden, allow_no_checks=True)
    assert result.ok and result.summary["true_rejects"] == 1


def test_a_golden_is_checked_only_for_runs_that_finished(bars, tmp_path):
    stops = write_pipeline(tmp_path, 'LOAD $input\nASSERT height == 1 "stops here"\n')
    result = run_dataset(stops, bars, golden=tmp_path / "golden", allow_no_checks=True)
    assert all(i.golden is None for i in result.images)


def test_two_inputs_with_one_name_would_share_a_golden(tmp_path):
    bars = make_bars(tmp_path / "bars", good=(60,), bad=(48,))
    cv2.imwrite(str(bars / "pass" / "bar_00_w60.jpg"), np.zeros((20, 20), np.uint8))
    with pytest.raises(DatasetError, match="share the name"):
        run_dataset(BAR_PIPELINE, bars, golden=tmp_path / "golden", allow_no_checks=True)


@pytest.fixture
def victim(tmp_path):
    path = tmp_path / "victim.txt"
    path.write_text("precious")
    return path


def test_update_never_writes_through_a_symlinked_golden_file(bars, pipeline, tmp_path, victim):
    golden = tmp_path / "golden"
    (golden / "pass").mkdir(parents=True)
    (golden / "pass" / "bar_00_w60.png").symlink_to(victim)
    result = run_dataset(pipeline, bars, golden=golden, update_golden=True)
    assert victim.read_text(encoding="utf-8") == "precious"
    assert result.exit_code == 1
    assert any("symbolic link" in m for m in messages(result))


def test_update_never_writes_into_a_symlinked_golden_folder(bars, pipeline, tmp_path):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    golden = tmp_path / "golden"
    golden.mkdir()
    (golden / "pass").symlink_to(elsewhere, target_is_directory=True)
    result = run_dataset(pipeline, bars, golden=golden, update_golden=True)
    assert list(elsewhere.iterdir()) == []
    assert any("symbolic link" in m for m in messages(result))


def test_artifacts_are_not_written_through_symlinks(bars, tmp_path, victim):
    golden, artifacts = tmp_path / "golden", tmp_path / "artifacts"
    run_dataset(write_pipeline(tmp_path, "LOAD $input\n"), bars, golden=golden, update_golden=True)
    (artifacts / "pass").mkdir(parents=True)
    (artifacts / "pass" / "bar_00_w60.actual.png").symlink_to(victim)
    dim = write_pipeline(tmp_path, "LOAD $input\nCONVERT_SCALE 1 2\n", "dim.pxl")
    result = run_dataset(dim, bars, golden=golden, artifacts=artifacts)
    assert victim.read_text(encoding="utf-8") == "precious"
    assert result.exit_code == 1 and any("symbolic link" in m for m in messages(result))


def test_artifact_folder_symlink_is_not_followed(bars, tmp_path):
    golden, artifacts, elsewhere = tmp_path / "golden", tmp_path / "artifacts", tmp_path / "elsewhere"
    run_dataset(write_pipeline(tmp_path, "LOAD $input\n"), bars, golden=golden, update_golden=True)
    artifacts.mkdir()
    elsewhere.mkdir()
    (artifacts / "pass").symlink_to(elsewhere, target_is_directory=True)
    dim = write_pipeline(tmp_path, "LOAD $input\nCONVERT_SCALE 1 2\n", "dim.pxl")
    run_dataset(dim, bars, golden=golden, artifacts=artifacts)
    assert list(elsewhere.iterdir()) == []


def test_an_oversized_golden_is_refused_from_its_header(bars, pipeline, tmp_path):
    import struct
    import zlib
    golden = tmp_path / "golden"
    run_dataset(pipeline, bars, golden=golden, update_golden=True)
    target = golden / "pass" / "bar_00_w60.png"
    ihdr = struct.pack(">IIBBBBB", 60000, 60000, 8, 0, 0, 0, 0)
    chunk = b"IHDR" + ihdr
    target.write_bytes(b"\x89PNG\r\n\x1a\n" + struct.pack(">I", len(ihdr)) + chunk
                       + struct.pack(">I", zlib.crc32(chunk)))
    for update in (False, True):
        result = run_dataset(pipeline, bars, golden=golden, update_golden=update)
        assert any("exceeds the limit" in m for m in messages(result))


def test_summary_line_counts_right_verdicts_with_a_missing_golden(bars, pipeline, tmp_path):
    from pixlang._style import Style
    from pixlang.testing import format_console
    result = run_dataset(pipeline, bars, golden=tmp_path / "golden", allow_no_checks=True)
    line = [ln for ln in format_console(result, Style(None)).splitlines() if " images: " in ln][0]
    assert "0 as expected" in line
    assert "2 right verdict but another mismatch" in line
