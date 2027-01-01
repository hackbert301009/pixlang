"""What an editor run may write inside the workspace: not only where, but which files.

A pipeline from someone else must not plant a file the tools around the editor execute
or trust (git hooks and config, pixlang.toml, plugin modules, scripts, other pipelines).
"""
from __future__ import annotations

import cv2
import numpy as np
import pytest

pytest.importorskip("flask")

from helpers import symlink

from pixlang.commands import registry as global_registry
from pixlang.commands.confine import DEFAULT_WRITE_EXTENSIONS, PathConfinementError, PathGuard
from pixlang.commands.registry import CommandRegistry
from pixlang.editor.server import create_app

TOKEN = "write-policy-token"
PAYLOAD = b'[core]\n\tfsmonitor = "touch PWNED"\n'


@pytest.fixture
def ws(tmp_path):
    root = tmp_path / "ws"
    (root / ".git").mkdir(parents=True)
    (root / ".git" / "config").write_text("[core]\n", encoding="utf-8")
    (root / "pixlang.toml").write_text("[plugins]\n", encoding="utf-8")
    data = np.frombuffer(PAYLOAD, np.uint8).reshape(1, -1)
    cv2.imwrite(str(root / "cfg.png"), data)
    return root


@pytest.fixture
def client(ws):
    app = create_app(ws, token=TOKEN, run_timeout=5.0)
    app.config["TESTING"] = True
    with app.test_client() as c:
        c.environ_base["HTTP_X_PIXLANG_TOKEN"] = TOKEN
        yield c


def run(client, code):
    return client.post("/api/run", json={"code": code, "path": "innocent.pxl"}).get_json()


def plant(client, stmt):
    return run(client, f'LOAD "cfg.png"\n{stmt}')


class TestRefused:
    @pytest.mark.parametrize("target", [
        ".git/config", ".vscode/tasks.json", ".github/x.png", ".env", "sub/.hidden.png",
        "pixlang.toml", "pixlang.TOML", "p.plugins.py", "run.py", "x.pxl", "a.toml", "a.cfg",
        "a.ini", "a.yml", "a.yaml", "a.json", "a.sh", "a.bat", "a.cmd", "a.ps1", "a.js",
        "a.html", "Makefile", "noext", "a.png.py", "CMakeLists.txt", "a.onnx",
    ])
    def test_save_raw_cannot_plant(self, client, ws, target):
        before = {p.relative_to(ws).as_posix(): p.read_bytes() for p in ws.rglob("*") if p.is_file()}
        res = plant(client, f'SAVE_RAW "{target}" gray8')
        assert not res["ok"]
        assert "editor" in res["error"] and "pixlang run" in res["error"]
        after = {p.relative_to(ws).as_posix(): p.read_bytes() for p in ws.rglob("*") if p.is_file()}
        assert after == before

    @pytest.mark.parametrize("stmt", [
        'SAVE ".git/x.png"', 'SAVE "a.py"', 'SAVE "a.toml"', 'HISTOGRAM_SAVE "a.py"',
        'HISTOGRAM_SAVE ".hist.png"', 'EXPORT_C_ARRAY "a.sh" img gray8',
        'EXPORT_C_ARRAY "CMakeLists.txt" img gray8', 'SAVE_RAW "a.h" gray8',
        'EXPORT_C_ARRAY ".git/a.h" img gray8',
    ])
    def test_other_writers_are_held_to_their_own_lists(self, client, ws, stmt):
        res = plant(client, stmt)
        assert not res["ok"]
        assert "editor" in res["error"]

    def test_save_each_template_and_rendered_name(self, client, ws):
        res = run(client, 'LOAD_GLOB "*.png"\nSAVE_EACH "out/{stem}.py"')
        assert not res["ok"]
        res = run(client, 'SET d ".git"\nLOAD_GLOB "*.png"\nSAVE_EACH "{d}/{stem}.png"')
        assert not res["ok"]
        assert not list((ws / ".git").glob("*.png"))

    def test_a_symlink_named_like_an_image_cannot_reach_a_denied_file(self, client, ws):
        symlink(ws / "pixlang.toml", ws / "alias.bin")
        res = plant(client, 'SAVE_RAW "alias.bin" gray8')
        assert not res["ok"]
        assert (ws / "pixlang.toml").read_text(encoding="utf-8") == "[plugins]\n"

    def test_a_symlinked_folder_into_a_dot_folder(self, client, ws):
        symlink(ws / ".git", ws / "g", directory=True)
        res = plant(client, 'SAVE_RAW "g/config" gray8')
        assert not res["ok"]
        assert (ws / ".git" / "config").read_text(encoding="utf-8") == "[core]\n"

    def test_the_message_names_the_rule_and_the_way_out(self, client):
        error = plant(client, 'SAVE_RAW ".git/config" gray8')["error"]
        assert "'.git'" in error and "starts with a dot" in error
        assert "pixlang run" in error
        error = plant(client, 'SAVE_RAW "pixlang.toml" gray8')["error"]
        assert ".raw" in error and ".bin" in error


class TestAllowed:
    @pytest.mark.parametrize("stmt,name", [
        ('SAVE "o.png"', "o.png"), ('SAVE "sub/o.JPG"', "sub/o.JPG"), ('SAVE "o.tiff"', "o.tiff"),
        ('SAVE_RAW "o.bin" gray8', "o.bin"), ('SAVE_RAW "o.raw" gray8', "o.raw"),
        ('EXPORT_C_ARRAY "o.h" img gray8', "o.h"), ('EXPORT_C_ARRAY "o.c" img gray8', "o.c"),
        ('HISTOGRAM_SAVE "h.png"', "h.png"),
    ])
    def test_ordinary_outputs(self, client, ws, stmt, name):
        res = plant(client, stmt)
        assert res["ok"], res["error"]
        assert (ws / name).is_file()

    def test_a_dot_in_the_workspace_path_itself_is_fine(self, tmp_path):
        root = tmp_path / ".work" / "ws"
        root.mkdir(parents=True)
        guard = PathGuard(root, [root], [root])
        assert guard.resolve("o.png", "write").endswith("o.png")


class TestGuardApi:
    def test_a_command_can_narrow_the_extensions(self, tmp_path):
        guard = PathGuard(tmp_path, [tmp_path], [tmp_path])
        with pytest.raises(PathConfinementError, match=r"\.csv"):
            guard.resolve("o.png", "write", (".csv",))
        assert guard.resolve("o.csv", "write", (".csv",))

    def test_default_is_images_only(self):
        assert ".png" in DEFAULT_WRITE_EXTENSIONS and ".py" not in DEFAULT_WRITE_EXTENSIONS


class TestRegistry:
    def test_every_write_path_has_an_allowlist(self):
        unsafe = {".py", ".pxl", ".toml", ".cfg", ".ini", ".yml", ".yaml", ".sh", ".bat", ".cmd",
                  ".ps1", ".js", ".html", ".onnx", ".pyw", ".exe", ".dll", ".so"}
        seen = 0
        for info in global_registry.list_info():
            if not set(info.paths.values()) & {"write", "template"}:
                continue
            seen += 1
            assert info.write_extensions, info.name
            assert all(e.startswith(".") and e == e.lower() for e in info.write_extensions)
            assert not unsafe & set(info.write_extensions), info.name
        assert seen >= 5

    def test_declared_extensions_need_a_write_path(self):
        r = CommandRegistry()
        with pytest.raises(ValueError, match="write"):
            r.register("X", paths={"path": "read"}, extensions=(".png",))(lambda image, path: image)

    def test_a_plugin_write_command_gets_images_only(self):
        r = CommandRegistry()
        r.register("X", paths={"path": "write"})(lambda image, path: image)
        assert r.get_info("X").write_extensions == DEFAULT_WRITE_EXTENSIONS
