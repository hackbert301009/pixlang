"""A pointer made from a pointer, and WITH, stay tied to the buffer they came from."""
import pytest

from pixlang.commands import registry
from pixlang.executor import Executor
from pixlang.parser import PixRuntimeError, parse

PRE = "ALLOC a 6 6 1 u8 0\nSET p &a[0:4, 0:4]\nSET q &p[1:2, 1:2]\n"


def run(source):
    ex = Executor(registry)
    ex.run(parse(source))
    return ex


@pytest.mark.parametrize("access", ["SET *q 1", "SET v *q"])
def test_derived_pointer_dies_with_free(access):
    with pytest.raises(PixRuntimeError, match="use-after-free"):
        run(PRE + f"FREE a\n{access}\n")


@pytest.mark.parametrize("change", ["ALLOC a 6 6", "BUF a (a + 1)"])
def test_derived_pointer_dies_with_reallocation(change):
    with pytest.raises(PixRuntimeError, match="dangling pointer"):
        run(PRE + f"{change}\nSET *q 1\n")


def test_derived_pointer_still_writes_through():
    ex = run(PRE + "SET *q 7\nSET v a[1, 1]\n")
    assert ex.context["vars"]["v"] == 7


@pytest.mark.parametrize("body", ["FREE a", "ALLOC a 6 6 1 u8 5"])
def test_with_body_that_frees_or_reallocates_cannot_write_back(body):
    with pytest.raises(PixRuntimeError, match="use-after-free|dangling pointer"):
        run("ALLOC a 6 6 1 u8 0\nSET p &a[0:2, 0:2]\nWITH *p\n " + body + "\nEND\n")
