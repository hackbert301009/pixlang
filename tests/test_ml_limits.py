"""A small model file must not be able to allocate gigabytes, and label files are bounded."""
import numpy as np
import onnx_builders as models
import pytest
from helpers import run_isolated

from pixlang.commands import registry
from pixlang.commands.errors import CommandError
from pixlang.commands.ml import MAX_LABEL_BYTES, MAX_LABEL_LINES, read_labels

pytest.importorskip("onnxruntime")

SCRIPT = """
import sys
import numpy as np
from pixlang.commands import registry
from pixlang.commands.errors import CommandError
try:
    registry.invoke("INFER", np.zeros((40, 40, 3), np.uint8), [sys.argv[1]], {})
    print("RAN")
except CommandError as exc:
    print("REFUSED", exc.message)
"""
MEMORY_CAP_MB = 3000          # the amplified output would need 4.8 GB


def test_a_declared_huge_output_is_refused_before_anything_runs(tmp_path):
    model = models.amplifier(tmp_path / "amp.onnx")
    done = run_isolated(SCRIPT, str(model), timeout=60, memory_mb=MEMORY_CAP_MB)
    assert done.stdout.startswith("REFUSED"), done.stdout + done.stderr
    assert "output0" in done.stdout and "limit" in done.stdout


def test_a_reasonable_output_is_not_refused(tmp_path):
    model = models.amplifier(tmp_path / "ok.onnx", dims=(1, 84, 100))
    result = registry.invoke("INFER", np.zeros((40, 40, 3), np.uint8), [str(model)], {})
    assert result["inference"]["outputs"][0]["shape"] == [1, 84, 100]


def test_a_labels_file_has_a_size_limit(tmp_path):
    big = tmp_path / "big.txt"
    big.write_text("x" * (MAX_LABEL_BYTES + 1))
    with pytest.raises(CommandError, match="labels file.*larger"):
        read_labels(str(big))


def test_a_labels_file_has_a_line_limit(tmp_path):
    many = tmp_path / "many.txt"
    many.write_text("\n" * (MAX_LABEL_LINES + 1))
    with pytest.raises(CommandError, match="lines"):
        read_labels(str(many))


def test_a_normal_labels_file_is_read(tmp_path):
    ok = tmp_path / "ok.txt"
    ok.write_text("cat\ndog\n\n")
    assert read_labels(str(ok)) == ["cat", "dog"]
