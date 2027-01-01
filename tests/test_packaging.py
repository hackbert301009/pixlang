"""What `pip install pixlang` ships: the editor's static files and the bundled examples."""
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent

pytest.importorskip("setuptools")
pytestmark = pytest.mark.skipif(not (REPO_ROOT / "pyproject.toml").is_file(),
                                reason="needs a source checkout")

BUILD_WHEEL = "from setuptools import build_meta; print(build_meta.build_wheel('dist'))"


@pytest.fixture(scope="module")
def wheel(tmp_path_factory):
    src = tmp_path_factory.mktemp("src")
    for name in ("pyproject.toml", "setup.py", "MANIFEST.in", "README.md", "LICENSE"):
        if (REPO_ROOT / name).is_file():
            shutil.copy(REPO_ROOT / name, src / name)
    shutil.copytree(REPO_ROOT / "pixlang", src / "pixlang",
                    ignore=shutil.ignore_patterns("__pycache__", "examples", "vendor-src"))
    shutil.copytree(REPO_ROOT / "examples", src / "examples",
                    ignore=shutil.ignore_patterns("out", "__pycache__", "*.png"))
    done = subprocess.run([sys.executable, "-c", BUILD_WHEEL], cwd=src,
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    return src / "dist" / done.stdout.strip().splitlines()[-1]


def test_wheel_contains_the_editor_static_files(wheel):
    names = set(zipfile.ZipFile(wheel).namelist())
    for needed in ("pixlang/editor/static/index.html", "pixlang/editor/static/vendor/cm6.js",
                   "pixlang/editor/static/js/app.js", "pixlang/editor/static/css/editor.css"):
        assert needed in names


def test_wheel_contains_the_examples_the_editor_lists(wheel):
    names = set(zipfile.ZipFile(wheel).namelist())
    assert "pixlang/examples/edge_detection.pxl" in names
    assert "pixlang/examples/sample.jpg" in names


def test_installed_editor_serves_its_page_scripts_and_examples(wheel, tmp_path):
    pytest.importorskip("flask")
    site = tmp_path / "site"
    zipfile.ZipFile(wheel).extractall(site)
    work = tmp_path / "work"
    work.mkdir()
    probe = (
        "import pixlang.editor.server as s\n"
        "import sys\n"
        "site, work = sys.argv[1:]\n"
        "assert s.__file__.startswith(site), s.__file__\n"
        "app = s.create_app(work, token='t', require_launch_secret=False)\n"
        "c = app.test_client(); c.environ_base['HTTP_X_PIXLANG_TOKEN'] = 't'\n"
        "assert c.get('/').status_code == 200\n"
        "assert c.get('/static/vendor/cm6.js').status_code == 200\n"
        "names = [e['name'] for e in c.get('/api/examples').get_json()['examples']]\n"
        "assert 'edge_detection' in names, names\n"
        "print('ok')\n")
    done = subprocess.run([sys.executable, "-c", probe, str(site), str(work)], cwd=work, capture_output=True, text=True,
                          env={"PYTHONPATH": str(site), "PATH": ""})
    assert done.stdout.strip() == "ok", done.stderr[-2000:]
