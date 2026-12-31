"""examples/v05/detect.pxl runs against the model that scripts/make_demo_onnx.py writes."""
from pathlib import Path

import cv2
import onnx_builders as models

from pixlang.commands import registry
from pixlang.executor import Executor
from pixlang.parser import parse

ROOT = Path(__file__).resolve().parent.parent
EXAMPLE = ROOT / "examples" / "v05" / "detect.pxl"
SAMPLE = ROOT / "examples" / "sample.jpg"


def run_example(tmp_path):
    model = models.demo.write_demo_detector(tmp_path / "models" / "demo_detector.onnx")
    out = tmp_path / "detect.png"
    source = (EXAMPLE.read_text(encoding="utf-8")
              .replace("models/demo_detector.onnx", model.as_posix())
              .replace("examples/sample.jpg", SAMPLE.as_posix())
              .replace("examples/v05/out/detect.png", out.as_posix()))
    ex = Executor(registry=registry)
    ex.run(parse(source, filename=str(EXAMPLE)))
    return ex, out


def test_the_example_finds_the_person_and_saves_the_annotated_image(tmp_path):
    ex, out = run_example(tmp_path)
    assert ex.context["vars"]["det_count"] == 1
    assert ex.context["vars"]["det_best_label"] == "person"
    assert ex.verdict.value == "PASS"
    assert ex.context["vars"]["det_best_w"] > 0
    annotated = cv2.imread(str(out))
    assert annotated.shape == cv2.imread(str(SAMPLE)).shape
    assert (annotated != cv2.imread(str(SAMPLE))).any()


def test_the_demo_script_writes_a_loadable_model(tmp_path, capsys):
    target = tmp_path / "nested" / "demo.onnx"
    assert models.demo.main([str(target)]) == 0
    models.onnx.checker.check_model(models.onnx.load(str(target)))
    assert str(target) in capsys.readouterr().out
