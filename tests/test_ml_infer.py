"""INFER decodes the common detector output layouts into boxes in the original image."""
import numpy as np
import onnx_builders as models
import pytest

from pixlang.commands import registry

pytest.importorskip("onnxruntime")

HEIGHT, WIDTH = 100, 200
# 200x100 into a 640x640 input: scale 3.2, bars of 160 rows above and below
SCALE = 3.2
BAR = 160

PERSON, DOG, CAT = 0, 16, 15
PERSON_BOX = (320, 320, 320, 160)       # cx cy w h in network pixels -> [50, 25, 100, 50]
PERSON_AGAIN = (326, 320, 320, 160)     # same person, 6 px to the right
DOG_BOX = (96, 224, 64, 64)             # -> [20, 10, 20, 20]


@pytest.fixture
def image():
    return np.full((HEIGHT, WIDTH, 3), 90, np.uint8)


def infer(tmp_path, image, tensor, *args, input_shape=models.demo.INPUT_SHAPE, ctx=None):
    path = models.constant(tmp_path / "m.onnx", tensor, input_shape)
    return registry.invoke("INFER", image, [str(path), *args], {} if ctx is None else ctx)


def found(result):
    return [(d["label"], d["confidence"], d["bbox"]) for d in result["detections"]]


def test_overlapping_boxes_are_merged_and_the_rest_mapped_back_to_the_image(tmp_path, image):
    tensor = models.yolo8([(PERSON, PERSON_BOX, 0.9), (PERSON, PERSON_AGAIN, 0.8),
                           (DOG, DOG_BOX, 0.7), (CAT, (320, 320, 40, 40), 0.1)])
    result = infer(tmp_path, image, tensor)
    assert found(result) == [("person", pytest.approx(0.9), [50, 25, 100, 50]),
                             ("dog", pytest.approx(0.7), [20, 10, 20, 20])]
    assert [d["class_id"] for d in result["detections"]] == [PERSON, DOG]


def test_the_image_itself_is_unchanged(tmp_path, image):
    result = infer(tmp_path, image, models.yolo8([(PERSON, PERSON_BOX, 0.9)]))
    assert np.array_equal(result["_image"], image)


def test_suppression_is_per_class(tmp_path, image):
    tensor = models.yolo8([(PERSON, PERSON_BOX, 0.9), (DOG, PERSON_AGAIN, 0.8)])
    assert [d["label"] for d in infer(tmp_path, image, tensor)["detections"]] == ["person", "dog"]


def test_a_looser_iou_threshold_keeps_both_overlapping_boxes(tmp_path, image):
    tensor = models.yolo8([(PERSON, PERSON_BOX, 0.9), (PERSON, PERSON_AGAIN, 0.8)])
    assert len(infer(tmp_path, image, tensor, 0.25, 0.99)["detections"]) == 2
    assert len(infer(tmp_path, image, tensor, 0.25, 0.45)["detections"]) == 1


@pytest.mark.parametrize("conf, expected", [(0.05, 3), (0.25, 2), (0.85, 1), (0.95, 0)])
def test_confidence_threshold(tmp_path, image, conf, expected):
    tensor = models.yolo8([(PERSON, PERSON_BOX, 0.9), (DOG, DOG_BOX, 0.7), (CAT, (560, 320, 40, 40), 0.1)])
    assert len(infer(tmp_path, image, tensor, conf)["detections"]) == expected


def test_default_confidence_is_a_quarter(tmp_path, image):
    tensor = models.yolo8([(PERSON, PERSON_BOX, 0.26), (DOG, DOG_BOX, 0.24)])
    assert [d["label"] for d in infer(tmp_path, image, tensor)["detections"]] == ["person"]


def test_transposed_layout_gives_the_same_boxes(tmp_path, image):
    tensor = models.yolo8([(PERSON, PERSON_BOX, 0.9), (DOG, DOG_BOX, 0.7)])
    straight = found(infer(tmp_path, image, tensor))
    assert found(infer(tmp_path, image, tensor.transpose(0, 2, 1).copy())) == straight


def test_yolov5_confidence_is_objectness_times_class_score(tmp_path, image):
    rows = np.zeros((1, 10, 85), np.float32)
    rows[0, 0, :4] = PERSON_BOX
    rows[0, 0, 4] = 0.5
    rows[0, 0, 5 + PERSON] = 0.8
    rows[0, 1, :4] = DOG_BOX
    rows[0, 1, 4] = 0.2
    rows[0, 1, 5 + DOG] = 0.9
    result = infer(tmp_path, image, rows, 0.3)
    assert found(result) == [("person", pytest.approx(0.4), [50, 25, 100, 50])]


@pytest.mark.parametrize("shape", [(1, 8, 6), (8, 6)])
def test_detections_that_were_already_suppressed_are_read_as_corners_score_class(
        tmp_path, image, shape):
    rows = np.zeros(shape, np.float32).reshape(8, 6)
    rows[0] = (160, 240, 480, 400, 0.9, PERSON)
    rows[1] = (64, 192, 128, 256, 0.1, DOG)
    result = infer(tmp_path, image, rows.reshape(shape))
    assert found(result) == [("class_0", pytest.approx(0.9), [50, 25, 100, 50])]


def test_normalised_coordinates_are_scaled_to_the_network_input(tmp_path, image):
    tensor = models.yolo8([(PERSON, tuple(v / 640 for v in PERSON_BOX), 0.9)])
    assert found(infer(tmp_path, image, tensor))[0][2] == [50, 25, 100, 50]


def test_boxes_are_clamped_to_the_image_and_empty_ones_dropped(tmp_path, image):
    tensor = models.yolo8([(PERSON, (0, 160, 100, 100), 0.9),        # sticks out left and top
                           (DOG, (320, 20, 40, 40), 0.8)])            # entirely in the top bar
    boxes = [d["bbox"] for d in infer(tmp_path, image, tensor)["detections"]]
    assert boxes == [[0, 0, 16, 16]]


def test_at_most_three_hundred_detections_are_returned_best_first(tmp_path, image):
    columns = 25
    rows = [(PERSON, (16 + 25 * (i % columns), 170 + 22 * (i // columns), 16, 16), 0.3 + 0.001 * i)
            for i in range(350)]
    detections = infer(tmp_path, image, models.yolo8(rows, candidates=400))["detections"]
    assert len(detections) == 300
    confidences = [d["confidence"] for d in detections]
    assert confidences == sorted(confidences, reverse=True)
    assert confidences[0] == pytest.approx(0.3 + 0.349)


def test_labels_come_from_the_labels_file(tmp_path, image):
    labels = tmp_path / "my.names"
    labels.write_text("alpha\nbeta\ngamma\n")
    tensor = models.yolo8([(2, PERSON_BOX, 0.9)], class_count=3, candidates=10)
    result = infer(tmp_path, image, tensor, 0.25, 0.45, str(labels))
    assert [d["label"] for d in result["detections"]] == ["gamma"]


def test_classes_without_a_name_are_called_class_id(tmp_path, image):
    tensor = models.yolo8([(5, PERSON_BOX, 0.9)], class_count=6, candidates=20)
    assert [d["label"] for d in infer(tmp_path, image, tensor)["detections"]] == ["class_5"]


def test_eighty_classes_use_the_coco_names(tmp_path, image):
    tensor = models.yolo8([(16, PERSON_BOX, 0.9), (79, DOG_BOX, 0.9)])
    labels = [d["label"] for d in infer(tmp_path, image, tensor)["detections"]]
    assert sorted(labels) == ["dog", "toothbrush"]


def test_labels_file_length_decides_which_dimension_holds_the_channels(tmp_path, image):
    labels = tmp_path / "three.names"
    labels.write_text("a\nb\nc\n")
    tensor = models.yolo8([(1, PERSON_BOX, 0.9)], class_count=3, candidates=5)   # [1, 7, 5]
    result = infer(tmp_path, image, tensor, 0.25, 0.45, str(labels))
    assert found(result) == [("b", pytest.approx(0.9), [50, 25, 100, 50])]


def test_the_smaller_dimension_is_taken_as_the_channels(tmp_path, image):
    tensor = models.yolo8([(3, PERSON_BOX, 0.9)], class_count=4, candidates=50)  # [1, 8, 50]
    assert [d["class_id"] for d in infer(tmp_path, image, tensor)["detections"]] == [3]
    flipped = tensor.transpose(0, 2, 1).copy()
    assert [d["class_id"] for d in infer(tmp_path, image, flipped)["detections"]] == [3]


def test_an_output_it_does_not_understand_gives_no_detections_and_a_note(tmp_path, image):
    result = infer(tmp_path, image, np.zeros((1, 2, 3, 4), np.float32))
    assert result["detections"] == []
    assert "not recognised" in result["inference"]["note"]


def test_a_score_vector_is_a_classification_with_the_top_five(tmp_path, image):
    scores = np.array([[0.0, 1.0, 5.0, 2.0, 0.5, 4.0, 3.0]], np.float32)
    result = infer(tmp_path, image, scores)
    top = result["classification"]
    assert [c["class_id"] for c in top] == [2, 5, 6, 3, 1]
    assert top[0]["label"] == "class_2"
    assert sum(c["confidence"] for c in top) < 1.0
    expected = np.exp(scores[0]) / np.exp(scores[0]).sum()
    assert top[0]["confidence"] == pytest.approx(float(expected[2]), abs=1e-4)
    assert result["detections"] == []


def test_scores_that_are_already_probabilities_are_not_softmaxed_again(tmp_path, image):
    probabilities = np.array([[0.1, 0.6, 0.3]], np.float32)
    top = infer(tmp_path, image, probabilities)["classification"]
    assert [(c["class_id"], c["confidence"]) for c in top] == [
        (1, pytest.approx(0.6)), (2, pytest.approx(0.3)), (0, pytest.approx(0.1))]


def test_inference_metadata_describes_the_run(tmp_path, image):
    result = infer(tmp_path, image, models.yolo8([(PERSON, PERSON_BOX, 0.9)]))
    info = result["inference"]
    assert info["model"].endswith("m.onnx")
    assert info["input_shape"] == [1, 3, 640, 640]
    assert info["outputs"] == [{"shape": [1, 84, 20], "dtype": "float32"}]
    assert info["ms"] >= 0 and "note" not in info
    assert result["outputs"][0].shape == (1, 84, 20)


def test_metadata_already_on_the_image_survives(tmp_path, image):
    result = infer(tmp_path, {"_image": image, "colorspace": "bgr"},
                   models.yolo8([(PERSON, PERSON_BOX, 0.9)]))
    assert result["colorspace"] == "bgr"


def test_infer_is_in_the_ml_category():
    assert registry.get_info("INFER").category == "ML"
    assert registry.get_info("INFER").usage.startswith("INFER <model:str> [conf:float=0.25]")


def test_a_check_on_the_best_box_fails_when_nothing_was_detected(tmp_path, image):
    import cv2

    from pixlang.executor import Executor
    from pixlang.parser import parse
    cv2.imwrite(str(tmp_path / "scene.png"), image)
    model = models.constant(tmp_path / "none.onnx", models.yolo8([]))
    ex = Executor(registry=registry)
    ex.run(parse(f'LOAD "{(tmp_path / "scene.png").as_posix()}"\nINFER "{model.as_posix()}"\n'
                 'DETECTIONS_TO_VARS\nCHECK $det_best_w < 500\n'))
    assert ex.verdict.value == "FAIL"
    assert ex.report().failed_checks[0].message == (
        "operand is not a number: det_best_w (nothing was detected)")
