"""Error text from a run in the editor does not show where the workspace lives."""
import pytest

pytest.importorskip("flask")

from pixlang.editor.payload import without_root  # noqa: E402


def test_a_posix_workspace_prefix_is_removed():
    assert without_root("cannot read '/home/me/ws/a.png'", "/home/me/ws", "/") == "cannot read 'a.png'"


def test_a_windows_workspace_prefix_is_removed_as_written_and_as_a_repr_shows_it():
    root = "C:\\Users\\me\\ws"
    plain = "cannot read C:\\Users\\me\\ws\\sub\\a.png"
    shown = repr("C:\\Users\\me\\ws\\sub\\a.png")
    assert without_root(plain, root, "\\") == "cannot read sub\\a.png"
    assert without_root(shown, root, "\\") == repr("sub\\a.png")


def test_other_folders_stay():
    assert without_root("'/home/me/other/a.png'", "/home/me/ws", "/") == "'/home/me/other/a.png'"
