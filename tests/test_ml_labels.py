"""How a labels file is read: BOM, blank lines, whitespace."""
import pytest

from pixlang.commands.errors import CommandError
from pixlang.commands.ml import read_labels


def write(tmp_path, data: bytes):
    path = tmp_path / "labels.names"
    path.write_bytes(data)
    return str(path)


def test_a_byte_order_mark_is_not_part_of_the_first_label(tmp_path):
    assert read_labels(write(tmp_path, b"\xef\xbb\xbfcat\ndog\n")) == ["cat", "dog"]


def test_names_are_stripped_and_windows_line_ends_are_fine(tmp_path):
    assert read_labels(write(tmp_path, b" cat \r\ndog\r\n\r\n")) == ["cat", "dog"]


def test_a_blank_line_in_the_middle_is_refused_with_its_number(tmp_path):
    with pytest.raises(CommandError, match=r"line 2 is blank in the labels file"):
        read_labels(write(tmp_path, b"cat\n\ndog\n"))


def test_a_whitespace_only_line_in_the_middle_counts_as_blank(tmp_path):
    with pytest.raises(CommandError, match="line 2 is blank"):
        read_labels(write(tmp_path, b"cat\n  \t\ndog\n"))


@pytest.mark.parametrize("separator", ["\u2028", "\u2029", "\x0b", "\x0c", "\x1c", "\x1d", "\x1e", "\x85"])
def test_only_newline_and_carriage_return_newline_end_a_class_name(tmp_path, separator):
    name = f"left{separator}right"
    assert read_labels(write(tmp_path, f"cat\n{name}\ndog\n".encode())) == ["cat", name, "dog"]


def test_a_lone_carriage_return_is_not_a_line_end(tmp_path):
    assert read_labels(write(tmp_path, b"cat\nba\rd\r\ndog\n")) == ["cat", "ba\rd", "dog"]
