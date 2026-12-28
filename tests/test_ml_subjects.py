"""detection_count: the number of detections on the current image, in ASSERT, CHECK and `_.`."""
import cv2
import numpy as np
import onnx_builders as models
import pytest
from helpers import pxl_path

from pixlang.commands import registry
from pixlang.executor import Executor, Verdict
from pixlang.linter import Linter, Severity
from pixlang.parser import PixAssertionError, PixRuntimeError, parse

PERSON_BOX = (320, 320, 320, 160)
DOG_BOX = (96, 224, 64, 64)


@pytest.fixture
def paths(tmp_path):
    cv2.imwrite(str(tmp_path / "scene.png"), np.full((100, 200, 3), 90, np.uint8))
    tensor = models.yolo8([(0, PERSON_BOX, 0.9), (16, DOG_BOX, 0.7)])
    models.constant(tmp_path / "m.onnx", tensor)
    return tmp_path / "scene.png", tmp_path / "m.onnx"


def run(paths, body):
    scene, model = paths
    ex = Executor(registry=registry)
    ex.run(parse(f'LOAD "{pxl_path(scene)}"\n{body.replace("MODEL", pxl_path(model))}\n'))
    return ex


def test_assert_reads_the_number_of_detections(paths):
    ex = run(paths, 'INFER "MODEL"\nASSERT detection_count == 2')
    assert ex.verdict is Verdict.PASS and ex.results == ()


def test_a_failed_assert_names_the_count(paths):
    with pytest.raises(PixAssertionError, match="detection_count >= 3, but got 2"):
        run(paths, 'INFER "MODEL"\nASSERT detection_count >= 3')


def test_check_records_the_result_and_its_message(paths):
    ex = run(paths, 'INFER "MODEL" 0.95\nCHECK detection_count >= 1 "nothing found"')
    (result,) = ex.context["results"]
    assert not result.passed and "nothing found" in result.message


def test_the_count_follows_filtering(paths):
    ex = run(paths, 'INFER "MODEL"\nFILTER_DETECTIONS person\nSET n _.detection_count')
    assert ex.context["vars"]["n"] == 1


def test_the_count_is_zero_before_any_inference(paths):
    ex = run(paths, "SET n _.detection_count\nASSERT detection_count == 0")
    assert ex.context["vars"]["n"] == 0


def test_the_attribute_form_works_in_expressions(paths):
    ex = run(paths, 'INFER "MODEL"\nASSERT _.detection_count + 1 == 3')
    assert ex.verdict is Verdict.PASS and ex.results == ()
    with pytest.raises(PixAssertionError):
        run(paths, 'INFER "MODEL"\nASSERT _.detection_count + 1 == 4')


def test_without_an_image_it_is_a_clear_error():
    with pytest.raises(PixRuntimeError, match="image"):
        Executor(registry=registry).run(parse("SET n _.detection_count\n"))


def test_a_bare_detection_count_in_set_is_flagged():
    diags = [d for d in Linter(registry).lint(parse('LOAD "a.png"\nSET n detection_count\nSAVE "o.png"\n'))
             if d.code == "PX013"]
    assert len(diags) == 1 and diags[0].severity is Severity.WARNING
    assert "_.detection_count" in diags[0].message
