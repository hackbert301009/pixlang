"""A path error names the file that was tried, in absolute form."""
import numpy as np
import pytest

from pixlang.commands import registry
from pixlang.commands.errors import CommandError
from pixlang.commands.image import write_image


def shown(path):
    """The path as an error message quotes it: a repr, so Windows backslashes are doubled."""
    return repr(str(path))


def test_load_names_the_absolute_path_and_the_current_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError) as info:
        registry.invoke("LOAD", None, ["x.png"], {})
    message = str(info.value)
    assert shown(tmp_path / "x.png") in message
    assert "current directory" in message and shown(tmp_path) in message


def test_load_of_an_absolute_path_does_not_repeat_the_directory(tmp_path):
    with pytest.raises(FileNotFoundError) as info:
        registry.invoke("LOAD", None, [str(tmp_path / "gone.png")], {})
    assert "current directory" not in str(info.value)
    assert "does not exist" in str(info.value)


def test_load_of_a_file_that_is_not_an_image_says_so(tmp_path):
    (tmp_path / "t.png").write_text("not an image")
    with pytest.raises(FileNotFoundError, match="exists but is not an image"):
        registry.invoke("LOAD", None, [str(tmp_path / "t.png")], {})


def test_find_template_names_the_absolute_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    image = np.zeros((20, 20), np.uint8)
    with pytest.raises(FileNotFoundError) as info:
        registry.invoke("FIND_TEMPLATE", image, ["tpl.png"], {"vars": {}})
    assert shown(tmp_path / "tpl.png") in str(info.value)


def test_infer_names_the_absolute_model_path(tmp_path, monkeypatch):
    pytest.importorskip("onnxruntime")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(CommandError) as info:
        registry.invoke("INFER", np.zeros((8, 8, 3), np.uint8), ["m.onnx"], {"vars": {}})
    assert shown(tmp_path / "m.onnx") in str(info.value)


def test_save_failure_names_the_absolute_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "taken.png").mkdir()
    with pytest.raises(OSError) as info:
        write_image("SAVE", "taken.png", np.zeros((4, 4), np.uint8))
    assert shown(tmp_path / "taken.png") in str(info.value)


def test_save_with_an_unknown_extension_lists_the_supported_ones(tmp_path):
    with pytest.raises(CommandError) as info:
        write_image("SAVE", str(tmp_path / "x.bmpp"), np.zeros((4, 4), np.uint8))
    message = str(info.value)
    assert "'.bmpp'" in message and ".png" in message and ".jpg" in message
    assert "OpenCV(" not in message
    assert not (tmp_path / "x.bmpp").exists()


@pytest.mark.parametrize("raw", ["C:\tmp\new.png", "dir\rname.png", "a\nb.png", "x\0y.png"])
def test_a_control_character_in_a_path_gets_a_backslash_hint(raw):
    with pytest.raises(FileNotFoundError, match="forward slashes"):
        registry.invoke("LOAD", None, [raw], {})


def test_a_backslash_path_written_in_a_pipeline_string_gets_the_hint():
    from pixlang.executor import Executor
    from pixlang.parser import parse
    with pytest.raises(Exception, match="forward slashes") as info:
        Executor(registry=registry).run(parse('LOAD "C:\\temp\\new.png"'))
    assert "double each backslash" in str(info.value)


def test_an_ordinary_missing_path_gets_no_hint(tmp_path):
    with pytest.raises(FileNotFoundError) as info:
        registry.invoke("LOAD", None, [str(tmp_path / "gone.png")], {})
    assert "forward slashes" not in str(info.value)


def test_save_into_a_folder_that_cannot_be_made_names_the_path_and_the_cause(tmp_path):
    (tmp_path / "file").write_text("x")
    with pytest.raises(OSError, match="Cannot create the folder") as info:
        write_image("SAVE", str(tmp_path / "file" / "sub" / "x.png"), np.zeros((4, 4), np.uint8))
    assert "forward slashes" not in str(info.value)


def test_save_to_a_backslash_path_gets_the_hint_when_the_folder_cannot_be_made(tmp_path):
    (tmp_path / "file").write_text("x")
    with pytest.raises(OSError, match="forward slashes"):
        write_image("SAVE", str(tmp_path / "file") + "/out\tdir/x.png", np.zeros((4, 4), np.uint8))
