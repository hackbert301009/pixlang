"""round(x, n) with a huge n answers or refuses at once instead of computing 10**n."""
import subprocess
import sys
import textwrap

import pytest

from pixlang.commands import registry
from pixlang.executor import Executor
from pixlang.parser import PixRuntimeError, parse


def value(expr):
    ex = Executor(registry)
    ex.run(parse(f"SET r_ ({expr})\n"))
    return ex.context["vars"]["r_"]


@pytest.mark.parametrize("expr,expected", [
    ("round(1234, -2)", 1200),
    ("round(1250, -2)", 1200),
    ("round(0, -300)", 0),
    ("round(5, 300)", 5),
    ("round(2.675, 2)", 2.67),
    ("round(7)", 7),
])
def test_ordinary_digits_still_work(expr, expected):
    assert value(expr) == expected


@pytest.mark.parametrize("n", ["-100000000", "100000000", "-1000", "1000"])
def test_absurd_digits_are_an_error(n):
    with pytest.raises(PixRuntimeError, match="ndigits"):
        value(f"round(0, {n})")


def test_absurd_digits_return_promptly():
    # a hang is the failure, so the check runs in a process with a timeout
    code = textwrap.dedent("""
        from pixlang.commands import registry
        from pixlang.executor import Executor
        from pixlang.parser import PixRuntimeError, parse
        try:
            Executor(registry).run(parse("SET r (round(0, -100000000))\\n"))
        except PixRuntimeError:
            pass
    """)
    subprocess.run([sys.executable, "-c", code], timeout=30, check=True)
