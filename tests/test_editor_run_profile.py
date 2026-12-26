"""The editor's run carries the profile (time and memory per line) only when the editor asks for it."""
import pytest

from pixlang.editor.server import create_app

TOKEN = "t" * 32
CODE = "ALLOC img 40 30 1 u8 90\nUSE img\nBLUR 3\nREPEAT 2\nBLUR 5\nEND\n"


@pytest.fixture
def client(tmp_path):
    app = create_app(tmp_path, token=TOKEN, run_timeout=5.0)
    with app.test_client() as c:
        c.environ_base["HTTP_X_PIXLANG_TOKEN"] = TOKEN
        yield c


def test_a_run_has_no_profile_unless_asked(client):
    data = client.post("/api/run", json={"code": CODE}).get_json()
    assert data["ok"] and "profile" not in data
    data = client.post("/api/run", json={"code": CODE, "profile": False}).get_json()
    assert "profile" not in data


def test_a_run_with_the_flag_carries_the_profile_of_the_cli(client):
    data = client.post("/api/run", json={"code": CODE, "profile": True}).get_json()
    lines = {row["line"]: row for row in data["profile"]["lines"]}
    assert set(lines) == {3, 5}
    assert lines[5]["calls"] == 2 and lines[5]["command"] == "BLUR"
    assert lines[3]["shape"] == [30, 40] and lines[3]["image_bytes"] == 1200
    assert data["profile"]["commands"] == 3


def test_anything_but_true_leaves_the_profile_off(client):
    data = client.post("/api/run", json={"code": CODE, "profile": "yes"}).get_json()
    assert "profile" not in data
