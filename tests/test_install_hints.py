"""Install commands shown to users work when pasted into a shell."""
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SOURCES = ["README.md", "CONTRIBUTING.md", "docs", "pixlang", "examples", "scripts"]
# `pip install flask>=3.0` redirects into a file named =3.0; `pip install pixlang[editor]` is
# globbed by zsh. Version specifiers and extras need quotes.
UNQUOTED = re.compile(r"""pip install\s+(?:-e\s+|-U\s+)?[^\s"'`)]*[\[<>=!~]""")
PYPI_CLAIM = re.compile(r"""pip install\s+(?:-U\s+)?["']?pixlang(?:\[|["'\s]|$)""")


def _files():
    for entry in SOURCES:
        path = REPO_ROOT / entry
        if path.is_file():
            yield path
        elif path.is_dir():
            yield from (p for p in path.rglob("*") if p.suffix in {".py", ".md", ".pxl"}
                        and "node_modules" not in p.parts)


@pytest.mark.skipif(not (REPO_ROOT / "README.md").is_file(), reason="needs a source checkout")
def test_pip_install_commands_quote_extras_and_version_specifiers():
    bad = [f"{p.relative_to(REPO_ROOT)}:{n}: {line.strip()}"
           for p in _files() for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1)
           if UNQUOTED.search(line)]
    assert bad == []


@pytest.mark.skipif(not (REPO_ROOT / "README.md").is_file(), reason="needs a source checkout")
def test_no_text_tells_users_to_install_pixlang_from_an_index_it_is_not_on():
    bad = [f"{p.relative_to(REPO_ROOT)}:{n}: {line.strip()}"
           for p in _files() if p.name not in {"CHANGELOG.md", "test_install_hints.py"}
           for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1)
           if PYPI_CLAIM.search(line) and "git+" not in line]
    assert bad == []
