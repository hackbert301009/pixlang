"""Config loader regressions."""
import textwrap

import pytest

from pixlang.commands import registry as default_registry
from pixlang.executor import Executor
from pixlang.parser import parse


def run(src, reg=None, path=None, **kw):
    ex = Executor(registry=reg or default_registry, pipeline_path=path, **kw)
    ex.run(parse(src, filename=str(path) if path else None))
    return ex


class TestConfigEdgeCases:

    def test_minimal_parser_lists_and_comments(self, tmp_path):
        from pixlang.config.loader import _simple_toml_parse
        f = tmp_path / "pixlang.toml"
        f.write_text(textwrap.dedent('''\
            [variables]
            width = 640   # px
            name = "a # b"
            esc = "q\\"x"
            lst = [1, 2.5, "x", true]
            hexv = 0xFF
            [lint]
            ignore = ["PX006", "PX009"]  # trailing
            [link]
            search_paths = ['lib']
        '''))
        data = _simple_toml_parse(f)
        assert data["variables"] == {"width": 640, "name": "a # b", "esc": 'q"x',
                                     "lst": [1, 2.5, "x", True], "hexv": 255}
        assert data["lint"]["ignore"] == ["PX006", "PX009"]
        assert data["link"]["search_paths"] == ["lib"]

    def test_minimal_parser_rejects_garbage(self, tmp_path):
        from pixlang.config.loader import _simple_toml_parse
        f = tmp_path / "pixlang.toml"
        f.write_text("@@@@broken@@@@\n")
        with pytest.raises(ValueError):
            _simple_toml_parse(f)

    def test_search_paths_and_loop_cap(self, tmp_path):
        from pixlang.config import load_config
        (tmp_path / "pixlang.toml").write_text(
            '[link]\nsearch_paths = ["lib"]\n[run]\nmax_loop_iterations = 50\n')
        cfg = load_config(tmp_path)
        assert cfg.link_search_paths == [(tmp_path / "lib").resolve()]
        assert cfg.max_loop_iterations == 50
