"""A result that could not be measured is NaN and can never pass a limit."""
import json
import math

import cv2
import numpy as np
import pytest

from pixlang import cli
from pixlang.commands import registry
from pixlang.executor import Executor
from pixlang.executor.reports import report_dict
from pixlang.executor.results import Verdict
from pixlang.parser import PixAssertionError, PixRuntimeError, parse

FLAT = 100


@pytest.fixture
def flat_png(tmp_path):
    path = tmp_path / "flat.png"
    cv2.imwrite(str(path), np.full((40, 80), FLAT, np.uint8))
    return path


def run(source, flat_png):
    ex = Executor(registry=registry)
    try:
        ex.run(parse(f'LOAD "{flat_png.as_posix()}"\n{source}'))
    except (PixAssertionError, PixRuntimeError) as exc:
        return ex, exc
    return ex, None


CALIPER_NONE = "CALIPER 0 0 80 40 h any 20 1.0 0\n"


@pytest.mark.parametrize("operator", ["<", "<=", ">", ">=", "==", "!="])
def test_check_against_a_missing_distance_fails_for_every_operator(flat_png, operator):
    ex, _ = run(CALIPER_NONE + f"CHECK $cal_dist {operator} 6.1\n", flat_png)
    assert ex.verdict is Verdict.FAIL
    check = ex.report().failed_checks[0]
    assert "operand is not a number: $cal_dist" in check.message or "cal_dist" in check.message


def test_negated_comparison_with_nan_does_not_pass(flat_png):
    ex, _ = run(CALIPER_NONE + "CHECK not ($cal_dist > 6.1)\n", flat_png)
    assert ex.verdict is Verdict.FAIL


def test_the_failure_names_the_variable_and_the_cause(flat_png):
    ex, _ = run("CALIBRATE 0.1\n" + CALIPER_NONE + "CHECK $cal_dist_mm < 6.1\n", flat_png)
    message = ex.report().failed_checks[0].message
    assert message == "operand is not a number: cal_dist_mm (no edge was found)"


def test_assert_shares_the_rule(flat_png):
    ex, exc = run(CALIPER_NONE + "ASSERT $cal_dist != 5\n", flat_png)
    assert isinstance(exc, PixAssertionError)
    assert "operand is not a number" in str(exc)
    assert ex.verdict is Verdict.FAIL


def test_a_chained_comparison_with_nan_fails(flat_png):
    ex, _ = run(CALIPER_NONE + "CHECK 0 < $cal_dist < 9\n", flat_png)
    assert ex.verdict is Verdict.FAIL


def test_a_number_still_passes(flat_png):
    ex, _ = run("SET x 5\nCHECK $x < 6\nCHECK $x != 4\n", flat_png)
    assert ex.verdict is Verdict.PASS


def test_one_edge_leaves_the_distance_missing(tmp_path):
    img = np.zeros((20, 80), np.uint8)
    img[:, 40:] = 200
    path = tmp_path / "step.png"
    cv2.imwrite(str(path), img)
    ex, _ = run("CALIPER 0 0 80 20 h any 20 1.0 1\nCHECK $cal_dist < 6.1\n", path)
    assert ex.verdict is Verdict.FAIL
    assert math.isnan(ex.context["vars"]["cal_dist"])
    assert not math.isnan(ex.context["vars"]["cal_pos1"])
    assert "only one edge" in ex.report().failed_checks[0].message


def test_missing_caliper_results_are_nan_scores_included(flat_png):
    ex, _ = run(CALIPER_NONE, flat_png)
    v = ex.context["vars"]
    assert v["cal_n"] == 0
    for name in ("cal_pos1", "cal_pos2", "cal_dist", "cal_score1", "cal_score2"):
        assert math.isnan(v[name]), name


def test_frame_with_an_unfound_template_says_why(flat_png, tmp_path):
    tpl = tmp_path / "tpl.png"
    rng = np.random.default_rng(1)
    cv2.imwrite(str(tpl), rng.integers(0, 256, (10, 10), dtype=np.uint8))
    scene = tmp_path / "scene.png"
    cv2.imwrite(str(scene), rng.integers(0, 256, (40, 80), dtype=np.uint8))
    ex, exc = run(f'FIND_TEMPLATE "{tpl.as_posix()}" 0.99\n'
                  "FRAME $tpl_x $tpl_y\n  CALIPER 0 0 5 5\nEND\n", scene)
    assert isinstance(exc, PixRuntimeError)
    text = str(exc)
    assert "[FRAME] the origin must be two finite numbers" in text
    assert "tpl_x (the template was not found" in text
    assert ex.verdict is Verdict.ERROR


def test_measure_of_nan_is_recorded_but_does_not_decide_the_verdict(flat_png):
    ex, _ = run(CALIPER_NONE + "MEASURE d $cal_dist\n", flat_png)
    assert ex.verdict is Verdict.PASS
    doc = report_dict(ex.report())
    assert doc["results"][0]["value"] is None
    json.loads(json.dumps(doc, allow_nan=False))


def test_cli_reports_a_missing_measurement_as_fail_and_csv_cell_is_empty(flat_png, tmp_path, capsys,
                                                                       monkeypatch):
    monkeypatch.chdir(tmp_path)
    pipeline = tmp_path / "p.pxl"
    pipeline.write_text(f'LOAD "{flat_png.as_posix()}"\n' + CALIPER_NONE
                        + "MEASURE d $cal_dist\nCHECK $cal_dist < 6.1\n")
    with pytest.raises(SystemExit) as stop:
        cli.main(["run", str(pipeline), "--report", str(tmp_path / "r.csv"),
                  "--report", str(tmp_path / "r.json")])
    out = capsys.readouterr().out
    assert stop.value.code == 1
    assert "NaN" in out and "not measured" in out
    assert (tmp_path / "r.csv").read_text(encoding="utf-8").splitlines()[1].split(",")[3] == ""
    assert json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))["results"][0]["value"] is None


def _strict(response):
    def refuse(token):
        raise AssertionError(f"bare {token} in the response")
    return json.loads(response.get_data(as_text=True), parse_constant=refuse)


def test_the_editor_never_sends_bare_nan_tokens(tmp_path):
    pytest.importorskip("flask")
    from pixlang.editor.server import create_app
    ws = tmp_path / "ws"
    ws.mkdir()
    app = create_app(ws, token="t", run_timeout=5.0)
    code = ("SET nothing (1e999 - 1e999)\nMEASURE d $nothing\nMEASURE big (1e999)\n"
            "CHECK $nothing < 1\n")
    with app.test_client() as client:
        client.environ_base["HTTP_X_PIXLANG_TOKEN"] = "t"
        run = client.post("/api/run", json={"code": code})
        body = _strict(run)
        assert body["results"][0]["value"] is None
        assert body["checks"][0]["passed"] is False
        assert "not a number" in body["checks"][0]["message"]
        debug = client.post("/api/debug/start", json={"code": "SET x (1e999 - 1e999)\nSET y 2\n",
                                                      "breakpoints": [2]})
        snap = _strict(debug)
        assert snap["session_id"]
        client.post("/api/debug/stop", json={})


def test_the_editor_json_provider_replaces_non_finite_numbers(tmp_path):
    pytest.importorskip("flask")
    from pixlang.editor.server import create_app
    app = create_app(tmp_path, token="t")
    text = app.json.dumps({"a": float("nan"), "b": [float("inf"), 1.5], "c": {"d": -float("inf")}})
    assert json.loads(text, parse_constant=lambda t: pytest.fail(t)) == {
        "a": None, "b": [None, 1.5], "c": {"d": None}}
