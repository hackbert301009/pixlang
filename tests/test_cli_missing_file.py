"""A pipeline file that does not exist is an error (exit 2) for every command that takes one."""
import pytest

from pixlang.cli import main


@pytest.mark.parametrize("command", ["run", "validate", "lint", "link", "watch", "plugins"])
def test_missing_pipeline_exits_2(command, tmp_path, capsys):
    with pytest.raises(SystemExit) as exit_info:
        main([command, str(tmp_path / "nonexist.pxl")])
    assert exit_info.value.code == 2
    assert "File not found" in capsys.readouterr().err
