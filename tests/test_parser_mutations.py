"""Mutated example programs: the parser accepts them or raises PixSyntaxError pointing inside the source."""
import random
import re
from pathlib import Path

import pytest

from pixlang.parser import PixSyntaxError, parse, parse_expression, tokenize

ROOT = Path(__file__).resolve().parent.parent
MUTATIONS = 500
LONGEST_INSERT = 2000        # sizes stay bounded so the test needs no clock

EXTRA = ['"', '\\', '\0', '\t', '\r', '\r\n', '\u202e', '\U0001F600', 'e\u0301', '\u200b', '(',
         ')', '[', ']', ':', '=', '$', '#', '&', '*', '-', '--', '<', '>', '<=', '//', '%', '~',
         '.', ',', '0x', '0b', '1e', '1e+', '\x7f', '\ufeff', '\u2028', '\x0c', '\x0b', '\x1b',
         'ß', 'İ', '١٢٣', '１２', 'END', 'ENDIF', 'ELSE', 'ROI_RESET', 'FRAME', 'FUNC f(', 'a=',
         'IF', ' AS ', '\\\n']
TOKENS = re.compile(r'"(?:[^"\\]|\\.)*"|\s+|\w+|.', re.S)


def corpus():
    sources = [p.read_text(encoding="utf-8") for p in sorted((ROOT / "examples").rglob("*.pxl"))]
    for doc in sorted((ROOT / "docs").glob("*.md")) + [ROOT / "README.md"]:
        text = doc.read_text(encoding="utf-8")
        sources += [m.group(1) for m in re.finditer(r"```(?:pxl|pixlang|text)?\n(.*?)```", text, re.S)]
    return [s for s in sources if s.strip()]


def mutate(rnd, text):
    for _ in range(rnd.randint(1, 4)):
        kind = rnd.randrange(12)
        lines = text.split("\n")
        tokens = TOKENS.findall(text)
        if kind == 0 and text:
            i = rnd.randrange(len(text))
            text = text[:i] + text[i + 1:]
        elif kind == 1:
            i = rnd.randrange(len(text) + 1)
            text = text[:i] + rnd.choice(EXTRA) + text[i:]
        elif kind == 2 and len(lines) > 1:
            del lines[rnd.randrange(len(lines))]
            text = "\n".join(lines)
        elif kind == 3:
            i = rnd.randrange(len(lines))
            lines.insert(i, lines[i])
            text = "\n".join(lines)
        elif kind == 4 and len(lines) > 1:
            i, j = rnd.randrange(len(lines)), rnd.randrange(len(lines))
            lines[i], lines[j] = lines[j], lines[i]
            text = "\n".join(lines)
        elif kind == 5 and tokens:
            del tokens[rnd.randrange(len(tokens))]
            text = "".join(tokens)
        elif kind == 6 and tokens:
            i = rnd.randrange(len(tokens))
            tokens.insert(i, tokens[i])
            text = "".join(tokens)
        elif kind == 7 and len(tokens) > 1:
            i, j = rnd.randrange(len(tokens)), rnd.randrange(len(tokens))
            tokens[i], tokens[j] = tokens[j], tokens[i]
            text = "".join(tokens)
        elif kind == 8:
            ending = rnd.choice(["\r\n", "\r", "\n\n", "\t\n", " \\\n", "\n\t"])
            text = text.replace("\n", ending, rnd.randint(1, 5))
        elif kind == 9:
            i = rnd.randrange(len(text) + 1)
            piece = rnd.choice(["1", " 1", "(", "a", '"x', "+1"])
            text = text[:i] + piece * rnd.choice([50, LONGEST_INSERT]) + text[i:]
        elif kind == 10:
            i = rnd.randrange(len(text) + 1)
            opener = rnd.choice(["(", "not ", "-", "&", "a["])
            text = text[:i] + opener * rnd.choice([5, 100, 400, 3000]) + "1" + text[i:]
        elif kind == 11 and tokens:
            tokens[rnd.randrange(len(tokens))] = rnd.choice(
                EXTRA + [str(rnd.randint(-5, 300)), "$x", "x"])
            text = "".join(tokens)
    return text


def random_text(rnd):
    pool = [chr(rnd.choice([rnd.randint(0, 127), rnd.randint(128, 0x2FFF),
                            rnd.randint(0x1F300, 0x1F64F)])) for _ in range(20)] + EXTRA
    return "".join(rnd.choice(pool) for _ in range(rnd.choice([0, 1, 5, 40, 300])))


def assert_located(error, source):
    lines = source.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    assert isinstance(error.lineno, int) and isinstance(error.offset, int)
    assert 1 <= error.lineno <= len(lines) + 1, (error.lineno, len(lines))
    line = lines[error.lineno - 1] if error.lineno <= len(lines) else ""
    assert 0 <= error.offset <= len(line) + 2, (error.offset, len(line))
    assert str(error) and error.pretty()


def test_corpus_is_not_empty():
    assert len(corpus()) > 30


def test_mutated_programs_parse_or_fail_with_a_located_syntax_error():
    rnd = random.Random(1)
    sources = corpus()
    for _ in range(MUTATIONS):
        roll = rnd.random()
        if roll < 0.8:
            text, mode = mutate(rnd, rnd.choice(sources)), "parse"
        elif roll < 0.9:
            text, mode = random_text(rnd), rnd.choice(["parse", "lex", "expression"])
        else:
            text, mode = mutate(rnd, rnd.choice(sources)), rnd.choice(["lex", "expression"])
        try:
            if mode == "parse":
                parse(text)
            elif mode == "lex":
                tokenize(text, newlines=True)
            else:
                parse_expression(text)
        except PixSyntaxError as error:
            assert_located(error, text)


@pytest.mark.parametrize("text", ["(" * 3000 + "1", "REPEAT 1\n" * 3000, "not " * 3000 + "1",
                                  "1" * 5000, "SET x " + "1" * 5000],
                         ids=["parentheses", "repeat", "not", "bare digits", "long integer"])
def test_extreme_inputs_are_syntax_errors_not_crashes(text):
    try:
        parse(text)
    except PixSyntaxError as error:
        assert_located(error, text)
