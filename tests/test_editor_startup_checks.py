"""`pixlang editor` refuses to start on a broken installation instead of serving 500s."""
import pytest

from pixlang import cli


def test_editor_without_its_static_files_says_so(tmp_path, monkeypatch, capsys):
    pytest.importorskip("flask")
    from pixlang.editor import server
    monkeypatch.setattr(server, "STATIC_DIR", tmp_path / "missing")
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["editor", "--no-browser", "--workspace", str(tmp_path)])
    assert exit_info.value.code != 0
    err = capsys.readouterr().err
    assert "index.html" in err and "reinstall" in err.lower()
