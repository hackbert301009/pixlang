"""--repeat: determinism is checked, instability is reported, runs stay isolated, plugins stay trusted-only."""
import math

import numpy as np
import pytest
from inspection_data import BAR_PIPELINE, make_bars, write_pipeline

from pixlang.commands.builtin import register_all
from pixlang.commands.registry import CommandRegistry
from pixlang.plugins import PluginLoader
from pixlang.testing import DatasetError, run_dataset
from pixlang.testing.results import KIND_ERROR, KIND_REPEAT

JITTER_PLUGIN = """import numpy as np

def register(registry):
    rng = np.random.default_rng(0)

    @registry.register("JITTER_WIDTH", source="jitter")
    def jitter_width(image, _ctx: dict = None):
        _ctx["vars"]["jitter"] = 60 + float(rng.normal(0, 0.5))
        return image

    @registry.register("NOISY_IMAGE", source="jitter")
    def noisy_image(image):
        return (image.astype(np.int16) + rng.integers(0, 2, image.shape)).astype(np.uint8)

    @registry.register("PROBE", source="jitter")
    def probe(image, _ctx: dict = None):
        _ctx["vars"]["probe"] = _ctx["vars"].get("probe", 0) + 1
        return image
"""

MEASURE_JITTER = """LOAD $input
JITTER_WIDTH
MEASURE jitter $jitter px
"""


@pytest.fixture
def registry():
    reg = CommandRegistry()
    register_all(reg)
    return reg


@pytest.fixture
def bars(tmp_path):
    return make_bars(tmp_path / "bars", good=(60,), bad=())


def with_plugin(tmp_path, registry, source, *, trusted):
    pipeline = write_pipeline(tmp_path, source)
    (tmp_path / "inspect.plugins.py").write_text(JITTER_PLUGIN)
    return pipeline, PluginLoader(registry, trust_local=trusted)


def test_a_deterministic_pipeline_is_stable_over_many_runs(bars):
    result = run_dataset(BAR_PIPELINE, bars, repeat=5, allow_no_checks=True)
    assert result.ok
    repeat = result.images[0].repeat
    assert repeat.runs == 5 and repeat.deterministic and repeat.unstable == ()


def test_single_run_has_no_repeat_section(bars):
    assert run_dataset(BAR_PIPELINE, bars, allow_no_checks=True).images[0].repeat is None


def test_random_measure_fails_the_test_with_spread(tmp_path, registry, bars):
    pipeline, loader = with_plugin(tmp_path, registry, MEASURE_JITTER, trusted=True)
    result = run_dataset(pipeline, bars, plugin_loader=loader, registry=registry, repeat=6, allow_no_checks=True)
    assert result.exit_code == 1
    image = result.images[0]
    assert [m.kind for m in image.mismatches] == [KIND_REPEAT]
    assert "jitter varied: range" in image.mismatches[0].message
    (unstable,) = image.repeat.unstable
    assert unstable.name == "jitter" and len(unstable.values) == 6
    assert unstable.maximum - unstable.minimum > 0
    assert unstable.stdev == pytest.approx(float(np.std(unstable.values)))
    assert math.isfinite(unstable.stdev)


def test_a_varying_final_image_is_reported(tmp_path, registry, bars):
    pipeline, loader = with_plugin(tmp_path, registry, "LOAD $input\nNOISY_IMAGE\n", trusted=True)
    result = run_dataset(pipeline, bars, plugin_loader=loader, registry=registry, repeat=3, allow_no_checks=True)
    assert result.exit_code == 1
    assert not result.images[0].repeat.image_stable
    assert "final image varied" in result.images[0].mismatches[0].message


def test_untrusted_plugin_is_not_loaded_so_its_commands_are_unknown(tmp_path, registry, bars):
    pipeline, loader = with_plugin(tmp_path, registry, MEASURE_JITTER, trusted=False)
    result = run_dataset(pipeline, bars, plugin_loader=loader, registry=registry, repeat=2, allow_no_checks=True)
    assert result.exit_code == 2
    assert result.images[0].mismatches[0].kind == KIND_ERROR
    assert "JITTER_WIDTH" in result.images[0].mismatches[0].message


def test_every_run_starts_with_a_fresh_context(tmp_path, registry):
    bars = make_bars(tmp_path / "bars", good=(60, 61), bad=(48,))
    pipeline, loader = with_plugin(
        tmp_path, registry, "LOAD $input\nPROBE\nMEASURE probe $probe\n", trusted=True)
    result = run_dataset(pipeline, bars, plugin_loader=loader, registry=registry, repeat=3, allow_no_checks=True)
    assert [i.measures["probe"] for i in result.images] == [1, 1, 1]
    assert result.images[0].repeat.deterministic


def test_repeat_must_be_positive(bars):
    with pytest.raises(DatasetError, match="--repeat"):
        run_dataset(BAR_PIPELINE, bars, repeat=0, allow_no_checks=True)


def test_repeats_do_not_keep_every_final_image(tmp_path):
    import tracemalloc
    bars = make_bars(tmp_path / "bars", good=(60,), bad=())
    pipeline = write_pipeline(tmp_path, "LOAD $input\nRESIZE 1500 1500\n")

    def peak(repeat):
        tracemalloc.start()
        try:
            run_dataset(pipeline, bars, repeat=repeat)
            return tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

    assert peak(8) < peak(1) * 3          # keeping every image would be 8 times

