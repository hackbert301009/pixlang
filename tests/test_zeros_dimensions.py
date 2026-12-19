"""ZEROS refuses the dimensions that ALLOC refuses."""
import pytest

from pixlang.commands import registry
from pixlang.executor import Executor
from pixlang.parser import PixRuntimeError, parse


@pytest.mark.parametrize("args", ["0, 3", "3, 0", "3, 3, 0", "-1, 3"])
def test_zeros_needs_positive_dimensions(args):
    with pytest.raises(PixRuntimeError, match="dimensions must be > 0"):
        Executor(registry).run(parse(f"SET z ZEROS({args})\n"))


def test_zeros_makes_a_buffer():
    ex = Executor(registry)
    ex.run(parse("SET z ZEROS(4, 2, 3)\nSET h z.height\nSET c z.channels\n"))
    assert ex.context["vars"]["h"] == 2 and ex.context["vars"]["c"] == 3
