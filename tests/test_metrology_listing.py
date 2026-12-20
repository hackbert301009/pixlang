"""How the metrology commands appear in the command listing the editor reads."""
import pytest

from pixlang.commands import registry

flask = pytest.importorskip("flask")

from pixlang.editor.server import create_app  # noqa: E402

METROLOGY = ["CALIBRATE", "CALIBRATE_FROM", "CALIPER", "FIND_TEMPLATE", "FIT_CIRCLE",
             "FIT_RECT", "LINE_PROFILE"]


@pytest.fixture
def language(tmp_path):
    app = create_app(tmp_path)
    with app.test_client() as client:
        client.environ_base["HTTP_X_PIXLANG_TOKEN"] = app.config["PIXLANG_TOKEN"]
        yield {c["name"]: c for c in client.get("/api/language").get_json()["commands"]}


def test_every_metrology_command_is_listed_in_its_category(language):
    assert sorted(n for n, c in language.items() if c["category"] == "Metrology") == METROLOGY


def test_usage_comes_from_the_docstring_first_line(language):
    for name in METROLOGY:
        assert language[name]["usage"].startswith(name)
        assert language[name]["summary"]


def test_optional_parameters_are_marked_optional(language):
    optional = {p["name"]: p["optional"] for p in language["CALIPER"]["params"]}
    assert optional == {"x": False, "y": False, "w": False, "h": False, "direction": True,
                        "polarity": True, "threshold": True, "sigma": True, "min_edges": True,
                        "edges": True}
    template = {p["name"]: p["optional"] for p in language["FIND_TEMPLATE"]["params"]}
    assert template == {"path": False, "min_score": True, "search_x": True, "search_y": True,
                        "search_w": True, "search_h": True}


def test_no_command_reads_a_path_without_declaring_it():
    assert not [n for n in METROLOGY if registry.get_info(n).undeclared_paths]


def test_editor_run_survives_the_result_buffers(tmp_path):
    app = create_app(tmp_path)
    code = ("ALLOC part 100 20 1 u8 40\nSET part[:, 30:70] 200\nUSE part\n"
            "CALIPER 0 0 100 20 h any 20 1.0 2\nLINE_PROFILE 5 10 95 10\n")
    with app.test_client() as client:
        client.environ_base["HTTP_X_PIXLANG_TOKEN"] = app.config["PIXLANG_TOKEN"]
        body = client.post("/api/run", json={"code": code, "filename": "m.pxl"}).get_json()
    assert body["ok"], body
    assert {"cal_edges", "profile"} <= {c["name"] for c in body["checkpoints"]}


def test_declared_variables_and_buffers_are_listed(language):
    caliper = language["CALIPER"]
    assert "cal_n" in caliper["defines"] and caliper["buffers"] == ["cal_edges"]
    assert language["STATS"]["defines"][0] == "{prefix}_mean"
    assert language["BLUR"]["defines"] == [] and language["BLUR"]["buffers"] == []
