"""pixlang.toml discovery and settings."""


class TestConfig:

    def test_default_config_when_no_file(self, tmp_path):
        from pixlang.config import load_config
        cfg = load_config(tmp_path)
        assert cfg.verbose      == False
        assert cfg.plugins      == True
        assert cfg.source_path  is None
        assert cfg.variables    == {}

    def test_discovers_toml_in_same_dir(self, tmp_path):
        from pixlang.config import load_config
        toml = tmp_path / "pixlang.toml"
        toml.write_text("[defaults]\nverbose = true\n")
        cfg = load_config(tmp_path)
        assert cfg.verbose     == True
        assert cfg.source_path == toml

    def test_discovers_toml_in_parent(self, tmp_path):
        from pixlang.config import load_config
        (tmp_path / "pixlang.toml").write_text("[defaults]\nverbose = true\n")
        sub = tmp_path / "sub" / "dir"
        sub.mkdir(parents=True)
        cfg = load_config(sub)
        assert cfg.verbose == True

    def test_variables_parsed(self, tmp_path):
        from pixlang.config import load_config
        (tmp_path / "pixlang.toml").write_text(
            "[variables]\nwidth = 640\nmode = \"fast\"\n"
        )
        cfg = load_config(tmp_path)
        assert cfg.variables["width"] == 640
        assert cfg.variables["mode"]  == "fast"

    def test_lint_ignore_parsed(self, tmp_path):
        from pixlang.config import load_config
        # Use Python 3.11+ tomllib format (list) — falls back to simple parser
        (tmp_path / "pixlang.toml").write_text('[lint]\nignore = "PX006"\n')
        cfg = load_config(tmp_path)
        assert isinstance(cfg.lint_ignore, list)

    def test_broken_toml_returns_defaults(self, tmp_path):
        import warnings

        from pixlang.config import load_config
        (tmp_path / "pixlang.toml").write_text("@@@@broken@@@@\n")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cfg = load_config(tmp_path)
        assert cfg.verbose == False   # should fall back to defaults


def test_every_setting_is_used_outside_the_config_package():
    """A key the loader parses but nothing reads misleads whoever writes it into pixlang.toml."""
    import dataclasses
    import re
    from pathlib import Path

    import pixlang
    from pixlang.config import PixLangConfig

    root = Path(pixlang.__file__).parent
    sources = "\n".join(p.read_text(encoding="utf-8") for p in root.rglob("*.py")
                        if root / "config" not in p.parents)
    unused = [f.name for f in dataclasses.fields(PixLangConfig)
              if f.name != "version" and not re.search(rf"\bcfg\.{f.name}\b", sources)]
    assert unused == []
