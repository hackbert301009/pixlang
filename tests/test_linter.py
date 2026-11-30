"""Linter rules."""
import textwrap

import pytest

from pixlang.commands.builtin import register_all, register_v03
from pixlang.commands.registry import CommandRegistry
from pixlang.linter import Linter, Severity
from pixlang.parser import parse


@pytest.fixture
def reg():
    r = CommandRegistry()
    register_all(r)
    register_v03(r)
    return r


class TestLinter:

    def _lint(self, source, reg=None):
        from pixlang.commands import registry as default_reg
        pipeline = parse(source)
        return Linter(reg or default_reg).lint(pipeline)

    def _codes(self, diags):
        return {d.code for d in diags}

    def test_clean_pipeline_no_errors(self):
        src = textwrap.dedent("""\
            LOAD "img.png"
            GRAYSCALE
            BLUR 5
            THRESHOLD 128
            FIND_CONTOURS
            DRAW_BOUNDING_BOXES
            SAVE "out.png"
        """)
        diags = self._lint(src)
        errors = [d for d in diags if d.severity == Severity.ERROR]
        assert not errors

    def test_px001_no_load(self):
        diags = self._lint("GRAYSCALE\nSAVE \"out.png\"")
        assert "PX001" in self._codes(diags)

    def test_px001_starts_with_load_ok(self):
        diags = self._lint("LOAD \"img.png\"\nGRAYSCALE\nSAVE \"out.png\"")
        assert "PX001" not in self._codes(diags)

    def test_px002_no_save(self):
        diags = self._lint("LOAD \"img.png\"\nGRAYSCALE")
        assert "PX002" in self._codes(diags)

    def test_px003_contours_no_draw(self):
        diags = self._lint("LOAD \"img.png\"\nFIND_CONTOURS\nSAVE \"out.png\"")
        assert "PX003" in self._codes(diags)

    def test_px003_contours_with_draw_ok(self):
        src = "LOAD \"img.png\"\nFIND_CONTOURS\nDRAW_BOUNDING_BOXES\nSAVE \"out.png\""
        diags = self._lint(src)
        assert "PX003" not in self._codes(diags)

    def test_px004_overlay_no_checkpoint(self):
        diags = self._lint("LOAD \"img.png\"\nOVERLAY \"snap\" 0.5\nSAVE \"out.png\"")
        assert "PX004" in self._codes(diags)

    def test_px004_overlay_with_checkpoint_ok(self):
        src = ("LOAD \"img.png\"\nCHECKPOINT \"snap\"\n"
               "OVERLAY \"snap\" 0.5\nSAVE \"out.png\"")
        diags = self._lint(src)
        assert "PX004" not in self._codes(diags)

    def test_px005_undefined_variable(self):
        diags = self._lint("LOAD \"img.png\"\nBLUR $undefined\nSAVE \"out.png\"")
        assert "PX005" in self._codes(diags)

    def test_px005_defined_variable_ok(self):
        src = "SET k 5\nLOAD \"img.png\"\nBLUR $k\nSAVE \"out.png\""
        diags = self._lint(src)
        assert "PX005" not in self._codes(diags)

    def test_px006_duplicate_command(self):
        src = "LOAD \"img.png\"\nBLUR 5\nBLUR 5\nSAVE \"out.png\""
        diags = self._lint(src)
        assert "PX006" in self._codes(diags)

    def test_px007_resize_after_filter(self):
        src = "LOAD \"img.png\"\nBLUR 5\nRESIZE 640 480\nSAVE \"out.png\""
        diags = self._lint(src)
        assert "PX007" in self._codes(diags)

    def test_px007_resize_before_filter_ok(self):
        src = "LOAD \"img.png\"\nRESIZE 640 480\nBLUR 5\nSAVE \"out.png\""
        diags = self._lint(src)
        assert "PX007" not in self._codes(diags)

    def test_px008_repeat_zero(self):
        src = "LOAD \"img.png\"\nREPEAT 0\nGRAYSCALE\nEND\nSAVE \"out.png\""
        diags = self._lint(src)
        assert "PX008" in self._codes(diags)

    def test_px009_empty_pipeline(self):
        diags = self._lint("")
        assert "PX009" in self._codes(diags)

    def test_px010_threshold_before_gray(self):
        src = "LOAD \"img.png\"\nTHRESHOLD 128\nGRAYSCALE\nSAVE \"out.png\""
        diags = self._lint(src)
        assert "PX010" in self._codes(diags)

    def test_px010_threshold_after_gray_ok(self):
        src = "LOAD \"img.png\"\nGRAYSCALE\nTHRESHOLD 128\nSAVE \"out.png\""
        diags = self._lint(src)
        assert "PX010" not in self._codes(diags)

    def test_px011_unknown_command(self):
        from pixlang.commands import registry
        src = "LOAD \"img.png\"\nFLY_TO_MOON\nSAVE \"out.png\""
        diags = self._lint(src, reg=registry)
        assert "PX011" in self._codes(diags)

    def test_severities_have_correct_types(self):
        diags = self._lint("")
        for d in diags:
            assert isinstance(d.severity, Severity)

    def test_rule_count(self):
        linter = Linter()
        assert linter.rule_count >= 11
