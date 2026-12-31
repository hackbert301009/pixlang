"""Windows reads some path spellings as something other than a file in the folder they appear in.

A network path makes resolving it contact the server, before the check that would refuse it; a
device name opens the device; ``name:stream`` reaches an alternate stream; a name ending in a dot
or a space is another file. The spellings are checked as written, on every platform (the check
only runs on Windows in the product; the tests make it run here).
"""
import sys

import pytest

from pixlang.commands import confine as confine_module
from pixlang.commands.confine import PathConfinementError, PathGuard, confine, windows_path_problem

REFUSED = [
    r"\\server\share\x.png",
    "//server/share/x.png",
    r"\\?\C:\Windows\win.ini",
    r"\\.\PhysicalDrive0",
    r"\\?\UNC\server\share\x.png",
    "CON", "con.png", "sub/NUL.txt", "aux", "COM1", "lpt9.pxl", "CONIN$", "sub\\prn.png",
    "con .png", "nul.", "COM\u00b9.png",
    "img.png:hidden", "img.png::$DATA", "a/b:c/x.png", "sub\\file.pxl:stream.pxl",
    "name.png.", "name.png ", "sub /x.png", "sub./x.png",
]

ACCEPTED = [
    "x.png", "sub/x.png", r"sub\x.png", "../x.png", "./x.png", "C:/data/x.png", r"C:\data\x.png",
    "console.png", "nullable.png", "com10.png", "comma.png", "aux_1.png", "a.b.c.png",
    "C:x.png", "/rooted/x.png", "out/*.png", "out/img_?.png",
]


@pytest.mark.parametrize("text", REFUSED)
def test_these_spellings_are_refused(text):
    assert windows_path_problem(text)


@pytest.mark.parametrize("text", ACCEPTED)
def test_ordinary_paths_are_not_flagged(text):
    assert windows_path_problem(text) is None


@pytest.fixture
def on_windows(monkeypatch):
    monkeypatch.setattr(confine_module, "_on_windows", lambda: True)


@pytest.mark.parametrize("text", REFUSED)
def test_confine_refuses_them_before_resolving_anything(on_windows, tmp_path, text):
    with pytest.raises(PathConfinementError, match="Windows"):
        confine(text, [tmp_path], "read", base=tmp_path)


@pytest.mark.parametrize("mode", ["read", "write", "glob", "template"])
def test_the_guard_refuses_a_network_path_in_every_mode(on_windows, tmp_path, mode):
    guard = PathGuard(tmp_path, [tmp_path], [tmp_path])
    with pytest.raises(PathConfinementError, match="Windows"):
        guard.resolve(r"\\attacker\share\*.png", mode)


def test_a_template_field_with_a_format_spec_is_not_an_alternate_stream(on_windows, tmp_path):
    guard = PathGuard(tmp_path, [tmp_path], [tmp_path])
    guard.resolve("out/{stem}_{index1:03d}.png", "template")


def test_without_windows_a_colon_or_a_device_name_is_an_ordinary_file_name(tmp_path, monkeypatch):
    monkeypatch.setattr(confine_module, "_on_windows", lambda: False)
    assert confine("con.png", [tmp_path], "write", base=tmp_path) == (tmp_path / "con.png").resolve()
    if sys.platform != "win32":     # pathlib on Windows itself reads 'a:b.png' as a path on drive A
        assert confine("a:b.png", [tmp_path], "write", base=tmp_path).name == "a:b.png"


def test_a_workspace_on_a_network_share_still_works(on_windows, tmp_path, monkeypatch):
    """The workspace folder is the embedder's choice; only a path that names a share of its own is refused."""
    share_root = r"\\fileserver\team\ws"
    text = share_root + r"\sub\x.png"
    confine_module.refuse_windows_path(text, [share_root])
    with pytest.raises(PathConfinementError, match="Windows"):
        confine_module.refuse_windows_path(r"\\other\team\ws\x.png", [share_root])
    with pytest.raises(PathConfinementError, match="device name"):
        confine_module.refuse_windows_path(share_root + r"\con.png", [share_root])
