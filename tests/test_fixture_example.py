"""examples/v05/fixture.pxl: one FRAME measures the part wherever the mark is; fixed coordinates do not."""
from pathlib import Path

import pytest

from pixlang.commands import registry
from pixlang.executor import Executor
from pixlang.parser import PixRuntimeError, parse

ROOT = Path(__file__).resolve().parent.parent
EXAMPLE = ROOT / "examples" / "v05" / "fixture.pxl"
NOMINAL_MARK = (50, 40)
GENERATED = ("fixture.png", "fixture_template.png")


@pytest.fixture(autouse=True)
def from_the_repository_root(monkeypatch):
    monkeypatch.chdir(ROOT)
    yield
    for name in GENERATED:
        (ROOT / "examples" / "v05" / "out" / name).unlink(missing_ok=True)


def run(source):
    executor = Executor(registry=registry, pipeline_path=EXAMPLE)
    executor.run(parse(source, filename=str(EXAMPLE)))
    return executor


def test_the_part_is_measured_in_every_picture():
    executor = run(EXAMPLE.read_text(encoding="utf-8"))
    assert executor.verdict.value == "PASS"
    assert executor.context["vars"]["fx"] == NOMINAL_MARK[0] + 3 * 13
    assert executor.context["vars"]["cal_dist"] == pytest.approx(50.0, abs=0.1)


def test_the_example_leaves_the_template_and_the_last_picture():
    run(EXAMPLE.read_text(encoding="utf-8"))
    for name in GENERATED:
        assert (ROOT / "examples" / "v05" / "out" / name).exists()


def test_measuring_at_the_nominal_position_only_works_for_the_first_picture():
    source = EXAMPLE.read_text(encoding="utf-8").replace(
        "FRAME $tpl_x $tpl_y", "FRAME {} {}".format(*NOMINAL_MARK))
    executor = Executor(registry=registry, pipeline_path=EXAMPLE)
    with pytest.raises(PixRuntimeError, match=r"\[CALIPER\] found 1 edge\(s\), expected at least 2"):
        executor.run(parse(source, filename=str(EXAMPLE)))
    assert executor.context["vars"]["fx"] == NOMINAL_MARK[0] + 13
    assert executor.context["vars"]["cal_dist"] == pytest.approx(50.0, abs=0.1)


def test_hand_written_offsets_give_the_same_measurement_as_the_frame():
    text = EXAMPLE.read_text(encoding="utf-8")
    by_hand = text.replace(
        "FRAME $tpl_x $tpl_y\n        CALIPER 30 0 70 20 h any 20 1.0 2\n    END",
        "CALIPER (round($tpl_x) + 30) (round($tpl_y)) 70 20 h any 20 1.0 2")
    assert by_hand != text
    framed, manual = run(text), run(by_hand)
    for name in ("cal_pos1", "cal_pos2", "cal_dist"):
        assert framed.context["vars"][name] == manual.context["vars"][name]
