"""Stray terminators and unterminated blocks."""
import pytest

from pixlang.parser import PixSyntaxError, parse


def syntax_error(src):
    with pytest.raises(PixSyntaxError) as info:
        parse(src)
    return info.value


class TestBlockTermination:

    @pytest.mark.parametrize("src,needle", [
        ("BLUR 3\nEND\nGRAYSCALE", "END without REPEAT"),
        ("BLUR 3\nENDIF", "ENDIF without IF"),
        ("ROI_RESET", "ROI_RESET without ROI"),
        ("ENDFUNC", "ENDFUNC without FUNC"),
        ("ELSE", "ELSE without IF"),
    ])
    def test_stray_terminator(self, src, needle):
        err = syntax_error(src)
        assert needle in err.msg
        assert isinstance(err, SyntaxError)

    def test_stray_end_location(self):
        err = syntax_error("BLUR 3\nEND\nGRAYSCALE")
        assert err.lineno == 2 and err.offset == 1

    @pytest.mark.parametrize("src,opener,closer", [
        ("REPEAT 3\nBLUR 3\n", "REPEAT", "END"),
        ("SET x 1\nIF x == 1\nBLUR 3", "IF", "ENDIF"),
        ("ROI 0 0 5 5\nBLUR 3", "ROI", "ROI_RESET"),
        ("WHILE true\nBLUR 3", "WHILE", "END"),
    ])
    def test_unterminated_block_names_opener(self, src, opener, closer):
        err = syntax_error(src)
        assert f"unterminated {opener}" in err.msg
        assert closer in err.msg
        assert f"line {src.splitlines().index(next(l for l in src.splitlines() if l.startswith(opener))) + 1}" in err.msg

    def test_wrong_terminator(self):
        err = syntax_error("SET x 1\nIF x == 1\nBLUR 3\nEND")
        assert "expected ENDIF" in err.msg and "found END" in err.msg
        assert err.lineno == 4
