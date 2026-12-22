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


@pytest.fixture
def started_editors(monkeypatch):
    flask = pytest.importorskip("flask")
    runs = []
    monkeypatch.setattr(flask.Flask, "run", lambda self, **kwargs: runs.append(kwargs))
    return runs


def test_editor_warns_when_the_workspace_is_the_home_directory(tmp_path, monkeypatch, capsys,
                                                                started_editors):
    monkeypatch.setattr("pathlib.Path.home", classmethod(lambda cls: tmp_path))
    cli.main(["editor", "--no-browser", "--workspace", str(tmp_path)])
    assert "home directory" in capsys.readouterr().err
    assert started_editors


def test_editor_warns_when_the_workspace_is_the_filesystem_root(capsys, started_editors):
    cli.main(["editor", "--no-browser", "--workspace", "/"])
    assert "filesystem root" in capsys.readouterr().err


def test_editor_stays_quiet_for_a_project_directory(tmp_path, capsys, started_editors):
    cli.main(["editor", "--no-browser", "--workspace", str(tmp_path)])
    assert capsys.readouterr().err == ""
