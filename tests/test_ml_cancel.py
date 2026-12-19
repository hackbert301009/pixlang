"""A model that never finishes (a Loop with a huge trip count) must stop when the run is cancelled."""
import cv2
import numpy as np
import onnx_builders as models
import pytest
from helpers import run_isolated

pytest.importorskip("onnxruntime")

SCRIPT = """
import sys, threading, time
import numpy as np
from pixlang.commands import registry
from pixlang.commands.cancel import CANCEL_KEY, RunCancelled

event = threading.Event()
ctx = {CANCEL_KEY: event, "vars": {}}
outcome = {}

def work():
    try:
        registry.invoke("INFER", np.zeros((40, 40, 3), np.uint8), [sys.argv[1]], ctx)
    except RunCancelled:
        outcome["cancelled"] = time.monotonic()
    except BaseException as exc:
        outcome["error"] = repr(exc)

worker = threading.Thread(target=work, daemon=True)
worker.start()
time.sleep(1.0)
asked = time.monotonic()
event.set()
worker.join(10)
print("alive" if worker.is_alive() else "done", outcome.get("error", ""),
      round(outcome.get("cancelled", asked + 99) - asked, 2))
names = sorted(t.name for t in threading.enumerate() if t is not threading.main_thread())
print(names)
"""


def test_infer_on_an_endless_model_ends_when_the_run_is_cancelled(tmp_path):
    model = models.endless_loop(tmp_path / "loop.onnx")
    done = run_isolated(SCRIPT, str(model), timeout=60)
    first, second = done.stdout.strip().splitlines()
    assert first.startswith("done"), done.stdout + done.stderr
    assert float(first.split()[-1]) < 5.0
    assert second == "[]", "a helper thread is still running"


def test_the_editor_stops_an_endless_model_at_its_time_limit(tmp_path):
    pytest.importorskip("flask")
    from pixlang.editor.server import create_app
    models.endless_loop(tmp_path / "loop.onnx")
    (tmp_path / "x.png").write_bytes(
        cv2.imencode(".png", np.zeros((40, 40, 3), np.uint8))[1].tobytes())
    app = create_app(tmp_path, token="t", run_timeout=1.0)
    app.config["TESTING"] = True
    with app.test_client() as client:
        client.environ_base["HTTP_X_PIXLANG_TOKEN"] = "t"
        res = client.post("/api/run", json={"code": 'LOAD "x.png"\nINFER "loop.onnx"'}).get_json()
        assert not res["ok"]
        assert "time limit" in res["error"].lower() or "timed out" in res["error"].lower()
        assert not res["error_info"].get("abandoned")
        again = client.post("/api/run", json={"code": 'LOAD "x.png"'}).get_json()
        assert again["ok"]
