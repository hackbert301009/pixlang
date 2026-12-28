"""Linter regressions."""
from pathlib import Path

from pixlang.commands import registry as default_registry
from pixlang.linter import Linter, Severity
from pixlang.parser import parse


class TestLinterEdgeCases:

    def lint(self, src, path=None, **kw):
        return Linter(default_registry, **kw).lint(
            parse(src, filename=str(path) if path else None), path=path)

    def codes(self, diags):
        return {d.code for d in diags}

    def test_flatten_descends_into_roi(self):
        d = self.lint('LOAD "a.png"\nROI 0 0 5 5\nFLY_X\nROI_RESET\nSAVE "o.png"')
        assert "PX011" in self.codes(d)

    def test_flatten_descends_into_else_and_loops(self):
        d = self.lint('LOAD "a.png"\nSET x 1\nIF x == 1\nELSE\nFIND_CONTOURS\nENDIF\n'
                      'SAVE "o.png"')
        assert "PX003" in self.codes(d)

    def test_px001_load_glob_ok(self):
        d = self.lint('LOAD_GLOB "*.jpg"\nGRAYSCALE\nSAVE_EACH "o/{stem}.png"')
        assert "PX001" not in self.codes(d)
        assert "PX002" not in self.codes(d)

    def test_px001_include_first_ok(self, tmp_path):
        (tmp_path / "load.pxl").write_text('LOAD "a.png"\n')
        main = tmp_path / "m.pxl"
        main.write_text('INCLUDE "load.pxl"\nGRAYSCALE\nSAVE "o.png"\n')
        d = self.lint(main.read_text(encoding="utf-8"), path=main)
        assert "PX001" not in self.codes(d)
        d2 = self.lint('INCLUDE "unknown.pxl"\nGRAYSCALE\nSAVE "o.png"')
        assert "PX001" not in self.codes(d2)

    def test_px001_included_file_checked(self, tmp_path):
        (tmp_path / "proc.pxl").write_text("GRAYSCALE\n")
        main = tmp_path / "m.pxl"
        main.write_text('INCLUDE "proc.pxl"\nSAVE "o.png"\n')
        assert "PX001" in self.codes(self.lint(main.read_text(encoding="utf-8"), path=main))

    def test_px005_order_aware(self):
        d = self.lint('LOAD "a.png"\nBLUR $k\nSET k 3\nSAVE "o.png"')
        msgs = [x.message for x in d if x.code == "PX005"]
        assert msgs and "SET later" in msgs[0]

    def test_px005_toml_vars(self, tmp_path):
        (tmp_path / "pixlang.toml").write_text("[variables]\nk = 5\n")
        main = tmp_path / "m.pxl"
        main.write_text('LOAD "a.png"\nBLUR $k\nSAVE "o.png"\n')
        assert "PX005" not in self.codes(self.lint(main.read_text(encoding="utf-8"), path=main))
        assert "PX005" in self.codes(self.lint(main.read_text(encoding="utf-8")))

    def test_px005_included_definitions(self, tmp_path):
        (tmp_path / "vars.pxl").write_text("SET k 3\n")
        main = tmp_path / "m.pxl"
        main.write_text('INCLUDE "vars.pxl"\nLOAD "a.png"\nBLUR $k\nSAVE "o.png"\n')
        assert "PX005" not in self.codes(self.lint(main.read_text(encoding="utf-8"), path=main))

    def test_px005_loop_vars(self):
        src = ('LOAD "a.png"\nREPEAT 2 AS i\nBLUR $i\nBLUR $ITER\nEND\n'
               'FOR j = 1 TO 2\nBLUR $j\nEND\nSAVE "o.png"')
        assert "PX005" not in self.codes(self.lint(src))
        assert "PX005" in self.codes(self.lint('LOAD "a.png"\nBLUR $ITER\nSAVE "o.png"'))

    def test_px004_no_repr_leak(self):
        d = self.lint('LOAD "a.png"\nOVERLAY snap 0.5\nSAVE "o.png"')
        msg = next(x.message for x in d if x.code == "PX004")
        assert "'snap'" in msg and "BareIdent" not in msg

    def test_px004_buffers_count(self):
        d = self.lint('LOAD "a.png"\nBUF snap\nOVERLAY "snap" 0.5\nSAVE "o.png"')
        assert "PX004" not in self.codes(d)

    def test_px008_zero_is_warning(self):
        d = self.lint('LOAD "a.png"\nREPEAT 0\nEND\nSAVE "o.png"')
        px8 = [x for x in d if x.code == "PX008"]
        assert px8 and px8[0].severity == Severity.WARNING
        d = self.lint('LOAD "a.png"\nREPEAT -2\nEND\nSAVE "o.png"')
        assert [x for x in d if x.code == "PX008"][0].severity == Severity.ERROR

    def test_internal_rule_error_reported(self, monkeypatch):
        from pixlang.linter import engine

        def broken(ctx, flat, registry):
            raise ValueError("boom")
        monkeypatch.setattr(engine, "_RULES", engine._RULES + [broken])
        d = self.lint('LOAD "a.png"\nSAVE "o.png"')
        assert any(x.code == "PX000" and "boom" in x.message for x in d)

    def test_lint_ignore(self, tmp_path):
        (tmp_path / "pixlang.toml").write_text('[lint]\nignore = ["PX002"]\n')
        main = tmp_path / "m.pxl"
        main.write_text('LOAD "a.png"\nGRAYSCALE\n')
        assert "PX002" not in self.codes(self.lint(main.read_text(encoding="utf-8"), path=main))
        assert "PX002" not in self.codes(self.lint(main.read_text(encoding="utf-8"), ignore=["PX002"]))

    def test_px012_typo_warning(self):
        d = self.lint('SET width 640\nLOAD "a.png"\nRESIZE widht 480\nSAVE "o.png"')
        px = [x for x in d if x.code == "PX012"]
        assert px and "$width" in px[0].message and px[0].line == 3
        d = self.lint('LOAD "a.png"\nGRAYSCALE\nHEATMAP jet\nSAVE "o.png"')
        assert "PX012" not in self.codes(d)

    def test_diagnostic_has_col(self):
        d = self.lint('LOAD "a.png"\n  FLY_X\nSAVE "o.png"')
        px = next(x for x in d if x.code == "PX011")
        assert (px.line, px.col) == (2, 3)

    def test_statement_alias_unique(self):
        import pixlang.parser.ast_nodes as an
        src = Path(an.__file__).read_text(encoding="utf-8")
        assert src.count("Statement = Union") == 1
