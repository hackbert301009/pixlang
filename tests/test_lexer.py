"""CRLF, number literals, binary minus, word classes, string escapes."""
from pathlib import Path

import pytest

from pixlang.commands import registry as default_registry
from pixlang.executor import Executor
from pixlang.parser import KEYWORDS, PixSyntaxError, parse, tokenize


def run(src, reg=None, path=None, **kw):
    ex = Executor(registry=reg or default_registry, pipeline_path=path, **kw)
    ex.run(parse(src, filename=str(path) if path else None))
    return ex


def syntax_error(src):
    with pytest.raises(PixSyntaxError) as info:
        parse(src)
    return info.value


class TestLexerEdgeCases:

    def test_crlf(self):
        p = parse('LOAD "a.png"\r\nBLUR 3\r\nGRAYSCALE\r\n')
        assert [c.name for c in p.commands] == ["LOAD", "BLUR", "GRAYSCALE"]
        assert p.commands[1].line == 2

    def test_cr_only(self):
        assert len(parse("BLUR 3\rGRAYSCALE").commands) == 2

    @pytest.mark.parametrize("text,value", [
        ("-1.5", -1.5), (".5", 0.5), ("1e3", 1000.0), ("2.5e-1", 0.25),
        ("0xFF", 255), ("0b1010", 10), ("-7", -7), ("0x1_0", 16),
    ])
    def test_number_literals(self, text, value):
        p = parse(f"SET v {text}")
        assert p.commands[0].value == value

    def test_binary_minus_not_negative_literal(self):
        toks = tokenize("5-3")
        assert [(t.type, t.value) for t in toks] == [("INT", "5"), ("OP", "-"), ("INT", "3")]
        assert run("SET v 5-3").context["vars"]["v"] == 2

    def test_spaced_minus_in_expression(self):
        assert run("SET a 10\nSET v $a -3").context["vars"]["v"] == 7

    def test_negative_args_still_negative(self):
        assert parse("ROTATE -90").commands[0].args == [-90]
        assert parse("BLUR -1").commands[0].args == [-1]
        assert parse("RESIZE $w -1").commands[0].args[1] == -1

    @pytest.mark.parametrize("name", ["Foo_bar", "X", "_tmp", "camelCase", "ABC_1"])
    def test_any_word_in_name_positions(self, name):
        p = parse(f"SET {name} 3\nFOR {name} = 1 TO 2\nEND")
        assert p.commands[0].var_name == name
        assert p.commands[1].var_name == name

    def test_word_classification(self):
        types = {t.value: t.type for t in tokenize("Foo_bar X width GRAYSCALE SET")}
        assert types == {"Foo_bar": "IDENT", "X": "COMMAND", "width": "IDENT",
                         "GRAYSCALE": "COMMAND", "SET": "KEYWORD"}

    def test_newline_terminates_statement(self):
        err = syntax_error("BLUR 3\n5")
        assert err.lineno == 2

    def test_continuation_still_works(self):
        p = parse("RESIZE \\\n  640 \\\n  480\nGRAYSCALE")
        assert p.commands[0].args == [640, 480]
        assert p.commands[1].line == 4

    def test_examples_parse(self):
        files = sorted((Path(__file__).resolve().parent.parent / "examples").rglob("*.pxl"))
        assert files, "no example pipelines found"
        for f in files:
            assert parse(f.read_text(encoding="utf-8"), filename=str(f)).commands

    @pytest.mark.parametrize("src,expected", [
        (r'"a\"b"', 'a"b'), (r'"a\\b"', "a\\b"), (r'"x\ny"', "x\ny"),
        (r'"t\tt"', "t\tt"), (r'"C:\data\img.png"', "C:\\data\\img.png"),
    ])
    def test_string_escapes(self, src, expected):
        assert parse(f"LOAD {src}").commands[0].args == [expected]

    def test_unterminated_string(self):
        err = syntax_error('BLUR 3\nLOAD "abc\n')
        assert "unterminated string" in err.msg
        assert (err.lineno, err.offset) == (2, 6)

    def test_multiline_string_line_counting(self):
        p = parse('DRAW_TEXT "a\nb" 1 2\nGRAYSCALE')
        assert p.commands[0].args[0] == "a\nb"
        assert p.commands[1].line == 3

    def test_columns(self):
        toks = tokenize("BLUR  $k")
        assert [t.col for t in toks] == [1, 7]

    def test_bad_character_location(self):
        err = syntax_error("BLUR 3\nBLUR @")
        assert (err.lineno, err.offset) == (2, 6)

    def test_syntax_error_attrs(self):
        with pytest.raises(PixSyntaxError) as info:
            parse("BLUR 3\nEND", filename="x.pxl")
        e = info.value
        assert e.filename == "x.pxl" and e.line == 2 and e.col == 1 and e.file == "x.pxl"
        assert "x.pxl:2:1: error:" in str(e)
        pretty = e.pretty()
        assert "    END" in pretty and "^" in pretty

    def test_keywords_complete(self):
        for kw in ["SET", "IF", "ELIF", "ELSE", "ENDIF", "REPEAT", "END", "WHILE",
                   "FOR", "TO", "STEP", "BREAK", "CONTINUE", "FUNC", "ENDFUNC",
                   "RETURN", "GLOBAL", "EXPORT", "IMPORT", "FROM", "AS", "ALLOC",
                   "BUF", "USE", "FREE", "WITH", "and", "or", "not", "true", "false"]:
            assert kw in KEYWORDS
        for t in tokenize(" ".join(sorted(KEYWORDS))):
            assert t.type == "KEYWORD"
