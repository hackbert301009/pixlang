"""CLASSIFY_TO_VARS turns the classification INFER attaches into variables."""
import math
import warnings

import cv2
import numpy as np
import onnx_builders as models
import pytest

from pixlang.commands import registry
from pixlang.executor import Executor
from pixlang.linter import Linter
from pixlang.parser import parse

SIZE = models.CLASSIFIER_SIZE
NAMES = "red\ngreen\nblue\n"


def colour(red, green, blue):
    image = np.empty((SIZE, SIZE, 3), np.uint8)
    image[:] = (blue, green, red)            # BGR
    return image


def run_pipeline(tmp_path, image, body):
    cv2.imwrite(str(tmp_path / "part.png"), image)
    ex = Executor(registry=registry)
    ex.run(parse(f'LOAD "{(tmp_path / "part.png").as_posix()}"\n{body}'))
    return ex


@pytest.fixture
def classifier(tmp_path):
    (tmp_path / "colours.names").write_text(NAMES)
    return models.colour_classifier(tmp_path / "colours.onnx")


def classify(tmp_path, model, image, *args, labels=True):
    ctx = {"vars": {}}
    names = [str(tmp_path / "colours.names")] if labels else []
    out = registry.invoke("INFER", image, [str(model), 0.25, 0.45, *names], ctx)
    registry.invoke("CLASSIFY_TO_VARS", out, list(args), ctx)
    return ctx["vars"]


def test_the_best_class_becomes_label_conf_and_index(tmp_path, classifier):
    v = classify(tmp_path, classifier, colour(220, 40, 30))
    assert v["cls_label"] == "red" and v["cls_index"] == 0
    assert v["cls_conf"] > 0.9


def test_each_colour_is_recognised(tmp_path, classifier):
    for pixel, label in [((20, 220, 30), "green"), ((20, 30, 220), "blue")]:
        assert classify(tmp_path, classifier, colour(*pixel))["cls_label"] == label


def test_the_top_three_are_ranked_and_the_first_repeats_the_best(tmp_path, classifier):
    v = classify(tmp_path, classifier, colour(200, 120, 10))
    assert [v[f"cls_{n}_label"] for n in (1, 2, 3)] == ["red", "green", "blue"]
    assert [v[f"cls_{n}_index"] for n in (1, 2, 3)] == [0, 1, 2]
    assert v["cls_1_conf"] > v["cls_2_conf"] > v["cls_3_conf"]
    assert (v["cls_label"], v["cls_conf"], v["cls_index"]) == (
        v["cls_1_label"], v["cls_1_conf"], v["cls_1_index"])
    assert sum(v[f"cls_{n}_conf"] for n in (1, 2, 3)) == pytest.approx(1.0, abs=1e-3)


def test_without_a_labels_file_the_label_is_the_class_number(tmp_path, classifier):
    assert classify(tmp_path, classifier, colour(10, 10, 220), labels=False)["cls_label"] == "class_2"


def test_a_prefix_renames_every_variable(tmp_path, classifier):
    v = classify(tmp_path, classifier, colour(220, 40, 30), "part")
    assert v["part_label"] == "red" and v["part_3_index"] in (1, 2)
    assert not [k for k in v if k.startswith("cls_")]


def test_ranks_beyond_the_classes_of_the_model_are_missing(tmp_path):
    (tmp_path / "colours.names").write_text(NAMES)
    model = models.colour_classifier(tmp_path / "two.onnx", class_count=2)
    v = classify(tmp_path, model, colour(220, 40, 30))
    assert v["cls_2_label"] == "green" and math.isfinite(v["cls_2_conf"])
    assert v["cls_3_label"] == ""
    assert math.isnan(v["cls_3_conf"]) and math.isnan(v["cls_3_index"])


def test_a_rank_the_model_cannot_fill_says_so(tmp_path):
    (tmp_path / "colours.names").write_text(NAMES)
    model = models.colour_classifier(tmp_path / "two.onnx", class_count=2)
    ex = run_pipeline(tmp_path, colour(220, 40, 30),
                      f'INFER "{model.as_posix()}"\nCLASSIFY_TO_VARS\nCHECK $cls_3_conf < 1\n')
    assert ex.report().failed_checks[0].message == (
        "operand is not a number: cls_3_conf (the model has only 2 classes)")


def test_nan_scores_leave_every_number_nan_and_the_label_empty(tmp_path):
    model = models.constant(tmp_path / "nan.onnx", np.full((1, 4), np.nan, np.float32))
    v = classify(tmp_path, model, colour(1, 2, 3), labels=False)
    assert v["cls_label"] == "" and v["cls_1_label"] == ""
    assert all(math.isnan(v[k]) for k in ("cls_conf", "cls_index", "cls_1_conf", "cls_3_index"))


def test_missing_values_say_why_in_a_failing_check(tmp_path):
    model = models.constant(tmp_path / "nan.onnx", np.full((1, 4), np.nan, np.float32))
    ex = run_pipeline(tmp_path, colour(1, 2, 3),
                      f'INFER "{model.as_posix()}"\nCLASSIFY_TO_VARS\nCHECK $cls_conf >= 0.9\n')
    assert ex.verdict.value == "FAIL"
    assert ex.report().failed_checks[0].message == (
        "operand is not a number: cls_conf (the model gave no usable class score)")


def test_pipeline_branches_on_the_label(tmp_path, classifier):
    (tmp_path / "colours.names").write_text(NAMES)
    source = (f'INFER "{classifier.as_posix()}" labels="{(tmp_path / "colours.names").as_posix()}"\n'
              'CLASSIFY_TO_VARS\nCHECK $cls_label == "green" "not green"\nCHECK $cls_conf >= 0.9\n')
    ex = run_pipeline(tmp_path, colour(20, 220, 30), source)
    assert ex.verdict.value == "PASS"


def test_a_detector_result_is_not_a_classification(tmp_path):
    model = models.constant(tmp_path / "det.onnx", models.yolo8([(0, (320, 320, 320, 160), 0.9)]))
    out = registry.invoke("INFER", colour(1, 2, 3), [str(model)], {})
    with pytest.raises(ValueError, match=r"\[CLASSIFY_TO_VARS\] .*not a classification.*DETECTIONS_TO_VARS"):
        registry.invoke("CLASSIFY_TO_VARS", out, [], {"vars": {}})


def test_without_infer_it_says_how_to_get_a_classification():
    with pytest.raises(ValueError, match=r"\[CLASSIFY_TO_VARS\] the image has no classification: run INFER"):
        registry.invoke("CLASSIFY_TO_VARS", colour(1, 2, 3), [], {"vars": {}})


def test_a_prefix_that_is_not_a_name_is_refused(tmp_path, classifier):
    out = registry.invoke("INFER", colour(1, 2, 3), [str(classifier)], {})
    with pytest.raises(ValueError, match="invalid variable prefix"):
        registry.invoke("CLASSIFY_TO_VARS", out, ["a b"], {"vars": {}})


def test_the_classification_survives_a_resize(tmp_path, classifier):
    ctx = {"vars": {}}
    out = registry.invoke("INFER", colour(220, 40, 30), [str(classifier)], ctx)
    out = registry.invoke("RESIZE", out, [10, 10], ctx)
    registry.invoke("CLASSIFY_TO_VARS", out, [], ctx)
    assert ctx["vars"]["cls_index"] == 0


def test_the_linter_knows_the_variables_it_writes():
    source = ('LOAD "a.png"\nINFER "m.onnx"\nCLASSIFY_TO_VARS\nSET a $cls_label\nSET b $cls_conf\n'
              'SET c $cls_index\nSET d $cls_2_label\nSET e $cls_3_conf\nSAVE "o.png"\n')
    found = [d for d in Linter(registry).lint(parse(source)) if d.code == "PX005"]
    assert found == []
    other = source.replace("CLASSIFY_TO_VARS", "CLASSIFY_TO_VARS part")
    assert len([d for d in Linter(registry).lint(parse(other)) if d.code == "PX005"]) == 5


def test_the_image_passes_through_unchanged(tmp_path, classifier):
    out = registry.invoke("INFER", colour(220, 40, 30), [str(classifier)], {})
    assert registry.invoke("CLASSIFY_TO_VARS", out, [], {"vars": {}}) is out


def scores_of(tmp_path, values):
    model = models.constant(tmp_path / "scores.onnx", np.array([values], np.float32))
    return classify(tmp_path, model, colour(1, 2, 3), labels=False)


@pytest.mark.parametrize("values, best", [
    ([0.9, 0.8, 0.1], 0.9),                 # sigmoid outputs of a multi-label model
    ([0.5, 0.25, 0.242], 0.5),              # probabilities that lost 0.008 to quantisation
    ([0.0, 0.0, 0.0], 0.0),
    ([1.0, 0.0, 0.0], 1.0),
])
def test_scores_inside_zero_and_one_are_confidences_as_they_are(tmp_path, values, best):
    assert scores_of(tmp_path, values)["cls_conf"] == pytest.approx(best, abs=1e-4)


def test_a_wide_quantised_vector_keeps_its_confidence(tmp_path):
    values = [0.0] * 1000
    values[7] = 0.97
    v = scores_of(tmp_path, values)
    assert v["cls_index"] == 7 and v["cls_conf"] == pytest.approx(0.97, abs=1e-4)


@pytest.mark.parametrize("values", [[2.0, 1.0, 0.1], [3.0, -1.0, 0.5], [-2.0, -3.0, -1.0]])
def test_scores_outside_zero_and_one_are_logits_and_get_a_softmax(tmp_path, values):
    v = scores_of(tmp_path, values)
    exp = np.exp(np.array(values) - max(values))
    assert v["cls_conf"] == pytest.approx(float((exp / exp.sum()).max()), abs=1e-4)
    assert v["cls_index"] == int(np.argmax(values))


def test_a_model_with_one_class_is_a_classifier(tmp_path):
    v = scores_of(tmp_path, [1.0])
    assert v["cls_label"] == "class_0" and v["cls_conf"] == 1.0
    assert math.isnan(v["cls_2_conf"])


def test_infinite_scores_are_not_numbers_and_stay_quiet(tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        v = scores_of(tmp_path, [np.inf, 1.0, -np.inf])
    assert v["cls_label"] == "" and math.isnan(v["cls_conf"])


@pytest.mark.parametrize("command", ["CLASSIFY_TO_VARS", "DETECTIONS_TO_VARS"])
def test_a_bare_true_as_prefix_is_the_word_the_user_wrote(classifier, command):
    out = registry.invoke("INFER", colour(1, 2, 3), [str(classifier)], {})
    ctx = {"vars": {}}
    if command == "CLASSIFY_TO_VARS":
        registry.invoke(command, out, [True], ctx)
    else:
        registry.invoke(command, {**out, "detections": []}, [True], ctx)
    assert any(name.startswith("true_") for name in ctx["vars"])
    assert not any(name.startswith("True_") for name in ctx["vars"])


@pytest.mark.parametrize("command", ["CLASSIFY_TO_VARS", "DETECTIONS_TO_VARS"])
@pytest.mark.parametrize("prefix", [5, 1.5])
def test_a_numeric_prefix_is_refused(classifier, command, prefix):
    out = registry.invoke("INFER", colour(1, 2, 3), [str(classifier)], {})
    with pytest.raises(ValueError, match=rf"\[{command}\] invalid variable prefix"):
        registry.invoke(command, out, [prefix], {"vars": {}})


@pytest.mark.parametrize("values", [[0.9999999, 1.0000001], [1.0000005, 0.0], [-0.0000005, 1.0]])
def test_probabilities_that_overshoot_by_rounding_are_kept(tmp_path, values):
    v = scores_of(tmp_path, values)
    assert v["cls_conf"] == pytest.approx(1.0, abs=1e-6)
    assert v["cls_conf"] <= 1.0


def test_an_overshoot_beyond_the_tolerance_is_a_logit_vector(tmp_path):
    v = scores_of(tmp_path, [0.0, 1.00001])
    assert v["cls_conf"] == pytest.approx(0.7311, abs=1e-3)


def test_logits_that_all_lie_in_zero_to_one_are_kept_as_probabilities(tmp_path):
    assert scores_of(tmp_path, [0.2, 0.9])["cls_conf"] == pytest.approx(0.9, abs=1e-4)
