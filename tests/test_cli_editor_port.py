"""`pixlang editor --port` accepts only a real TCP port."""
import pytest

from pixlang.cli import main


@pytest.mark.parametrize("port", ["99999", "0", "-1", "65536", "http"])
def test_editor_rejects_a_port_outside_the_valid_range(port, capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["editor", "--port", port, "--no-browser"])
    assert exit_info.value.code == 2
    assert "port" in capsys.readouterr().err.lower()
