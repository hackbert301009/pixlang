"""The VS Code extension: its manifest points at real files and its node tests pass."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

EXTENSION = Path(__file__).resolve().parent.parent / "editors" / "vscode"


@pytest.fixture(scope="module")
def manifest():
    return json.loads((EXTENSION / "package.json").read_text(encoding="utf-8"))


def test_manifest_files_exist(manifest):
    contributes = manifest["contributes"]
    paths = [manifest["main"], manifest["icon"]]
    paths += [lang["configuration"] for lang in contributes["languages"]]
    paths += [grammar["path"] for grammar in contributes["grammars"]]
    for path in paths:
        assert (EXTENSION / path).is_file(), path


def test_json_files_parse():
    for path in EXTENSION.glob("**/*.json"):
        if "node_modules" in path.parts:
            continue
        json.loads(path.read_text(encoding="utf-8"))


def test_the_extension_has_no_runtime_dependencies(manifest):
    assert "dependencies" not in manifest


def test_packaged_files_are_listed_in_vscodeignore(manifest):
    ignore = (EXTENSION / ".vscodeignore").read_text(encoding="utf-8").splitlines()
    assert ignore[0] == "**"
    for needed in ("extension.js", "data/commands.json", "syntaxes/pixlang.tmLanguage.json",
                   "language-configuration.json", "images/icon.png"):
        assert f"!{needed}" in ignore
    assert not any(line.startswith("!test") or line.startswith("!node_modules") for line in ignore)


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_node_tests_pass():
    # the grammar test skips itself unless `npm ci` was run in editors/vscode
    files = sorted(str(p) for p in (EXTENSION / "test").glob("*.test.js"))
    done = subprocess.run(["node", "--test", *files], capture_output=True, text=True,
                          timeout=120, cwd=EXTENSION)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-1000:]
