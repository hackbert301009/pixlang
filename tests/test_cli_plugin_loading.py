"""lint, plugins and watch load plugins by the same trust rules as run."""
import io
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from pixlang.commands.builtin import register_all
from pixlang.commands.registry import CommandRegistry
from pixlang.watcher import Watcher

REPO = Path(__file__).resolve().parent.parent
PLUGIN = ("def register(registry):\n"
          "    @registry.register('CUSTOM_CMD', source='t')\n"
          "    def _c(image):\n        return image\n")


def cli(*args, cwd):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO) + os.pathsep + env.get("PYTHONPATH", "")
    env["PIXLANG_PLUGIN_DIR"] = str(cwd / "no_user_plugins")
    return subprocess.run([sys.executable, "-m", "pixlang.cli", *args], cwd=cwd,
                          capture_output=True, text=True, env=env)


@pytest.fixture
def project(tmp_path):
    cv2.imwrite(str(tmp_path / "in.png"), np.full((20, 30, 3), 90, np.uint8))
    (tmp_path / "p.pxl").write_text('LOAD "in.png"\nCUSTOM_CMD\nSAVE "out.png"\n')
    (tmp_path / "p.plugins.py").write_text(PLUGIN)
    return tmp_path


def test_lint_loads_a_plugin_trusted_by_config(project):
    (project / "pixlang.toml").write_text("[plugins]\ntrust_local = true\n")
    r = cli("lint", "p.pxl", cwd=project)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "PX011" not in r.stdout


def test_lint_loads_a_plugin_with_the_flag(project):
    r = cli("lint", "p.pxl", "--trust-plugins", cwd=project)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "PX011" not in r.stdout


def test_lint_does_not_call_a_command_of_an_untrusted_plugin_unknown(project):
    r = cli("lint", "p.pxl", cwd=project)
    assert r.returncode == 0, r.stdout
    assert "CUSTOM_CMD" in r.stdout and "p.plugins.py" in r.stdout
    assert "not trusted" in r.stdout and "--trust-plugins" in r.stdout


def test_lint_still_reports_an_unknown_command_without_a_plugin(project):
    (project / "p.plugins.py").unlink()
    r = cli("lint", "p.pxl", cwd=project)
    assert r.returncode == 1 and "Unknown command 'CUSTOM_CMD'" in r.stdout


def test_lint_no_plugins_never_runs_the_plugin_file_and_says_so(project):
    (project / "pixlang.toml").write_text("[plugins]\ntrust_local = true\n")
    (project / "p.plugins.py").write_text("open('RAN', 'w').close()\n" + PLUGIN)
    r = cli("lint", "p.pxl", "--no-plugins", cwd=project)
    assert not (project / "RAN").exists()
    assert "PX011" in r.stdout and "CUSTOM_CMD" in r.stdout and "p.plugins.py" in r.stdout
    assert "--no-plugins" in r.stdout and "was not loaded" in r.stdout


def test_lint_no_plugins_still_calls_a_missing_command_unknown_without_a_plugin_file(project):
    (project / "p.plugins.py").unlink()
    r = cli("lint", "p.pxl", "--no-plugins", cwd=project)
    assert r.returncode == 1 and "Unknown command 'CUSTOM_CMD'" in r.stdout


def test_plugins_lists_the_local_plugin_of_a_pipeline(project):
    (project / "pixlang.toml").write_text("[plugins]\ntrust_local = true\n")
    r = cli("plugins", "p.pxl", cwd=project)
    assert "CUSTOM_CMD" in r.stdout


def test_plugins_without_a_pipeline_looks_at_plugin_files_in_the_folder(project):
    r = cli("plugins", "--trust-plugins", cwd=project)
    assert "CUSTOM_CMD" in r.stdout


def test_plugins_reports_an_untrusted_local_plugin(project):
    r = cli("plugins", cwd=project)
    assert "p.plugins" in r.stdout and "not trusted" in r.stdout


@pytest.fixture
def reg():
    r = CommandRegistry()
    register_all(r)
    return r


def test_watch_lint_sees_commands_of_a_trusted_plugin(project, reg, monkeypatch):
    monkeypatch.chdir(project)
    out = io.StringIO()
    watcher = Watcher(project / "p.pxl", reg, trust_plugins=True, stream=out)
    assert watcher.run_once() is True, out.getvalue()
    assert "PX011" not in out.getvalue()


def test_watch_lint_knows_the_variables_it_runs_with(project, reg, monkeypatch):
    monkeypatch.chdir(project)
    (project / "p.pxl").write_text('LOAD "in.png"\nBLUR $k\nSAVE "out.png"\n')
    out = io.StringIO()
    watcher = Watcher(project / "p.pxl", reg, variables={"k": 3}, stream=out)
    assert watcher.run_once() is True, out.getvalue()
    assert "PX005" not in out.getvalue()
