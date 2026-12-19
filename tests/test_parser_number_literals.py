"""A number glued to a word is a syntax error in command arguments, as it is after SET."""
import pytest

from pixlang.parser import PixSyntaxError, parse


@pytest.mark.parametrize("source", [
    "RESIZE 1_000 2",
    "RESIZE 1.5_0 2",
    "RESIZE 2 1_000",
    "BLUR 3px",
    "THRESHOLD 100 mode=1_0",
])
def test_number_glued_to_a_word_is_rejected(source):
    with pytest.raises(PixSyntaxError, match="directly after a number"):
        parse(source)


def test_set_rejects_the_same_text():
    with pytest.raises(PixSyntaxError):
        parse("SET x 1_000")


@pytest.mark.parametrize("source", ["RESIZE 0x1_F 2", "RESIZE 0b1_0 2", "RESIZE 4 5", "RESIZE -4 5"])
def test_underscores_stay_valid_in_hex_and_binary(source):
    parse(source)
