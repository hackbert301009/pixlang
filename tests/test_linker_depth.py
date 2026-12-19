"""A long chain of imports or includes is a link diagnostic, not a RecursionError."""
import pytest

from pixlang.linker import MAX_LINK_DEPTH, link
from pixlang.parser import PixLinkError


def write_chain(tmp_path, length, directive):
    for i in range(length):
        nxt = f"m{i + 1}.pxl"
        body = f'{directive} "{nxt}"\n' if i + 1 < length else "SET end_ 1\n"
        (tmp_path / f"m{i}.pxl").write_text(body)
    return tmp_path / "m0.pxl"


def codes(error):
    return [d.code for d in error.diagnostics]


@pytest.mark.parametrize("directive", ["IMPORT", "INCLUDE"])
def test_a_chain_past_the_limit_is_reported(tmp_path, directive):
    entry = write_chain(tmp_path, MAX_LINK_DEPTH + 40, directive)
    with pytest.raises(PixLinkError) as err:
        link(entry)
    assert "LNK018" in codes(err.value)
    assert f"limit {MAX_LINK_DEPTH}" in str(err.value)


@pytest.mark.parametrize("directive", ["IMPORT", "INCLUDE"])
def test_a_long_ring_is_reported_without_a_recursion_error(tmp_path, directive):
    size = 1200
    for i in range(size):
        (tmp_path / f"r{i}.pxl").write_text(f'{directive} "r{(i + 1) % size}.pxl"\n')
    with pytest.raises(PixLinkError) as err:
        link(tmp_path / "r0.pxl")
    assert {"LNK018"} <= set(codes(err.value))


@pytest.mark.parametrize("directive", ["IMPORT", "INCLUDE"])
def test_a_chain_within_the_limit_links(tmp_path, directive):
    entry = write_chain(tmp_path, MAX_LINK_DEPTH // 2, directive)
    link(entry)
