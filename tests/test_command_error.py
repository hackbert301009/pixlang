"""CommandError keeps the rendered text of the old ValueError messages."""
from __future__ import annotations

import copy
import pickle

import numpy as np
import pytest

from pixlang.commands import registry
from pixlang.commands.errors import CommandError
from pixlang.commands.registry import UnknownCommandError


def test_renders_with_the_command_in_brackets():
    err = CommandError("RESIZE", "width and height must be > 0, got 0x0")
    assert str(err) == "[RESIZE] width and height must be > 0, got 0x0"
    assert err.command == "RESIZE"
    assert err.message == "width and height must be > 0, got 0x0"


def test_is_a_value_error_and_survives_copy_and_pickle():
    err = CommandError("CROP", "bad")
    assert isinstance(err, ValueError)
    for clone in (copy.copy(err), pickle.loads(pickle.dumps(err))):
        assert (clone.command, clone.message, str(clone)) == ("CROP", "bad", "[CROP] bad")


def test_a_command_raises_it_with_its_own_name():
    img = np.zeros((4, 4, 3), np.uint8)
    with pytest.raises(CommandError) as info:
        registry.invoke("RESIZE", img, [0, 0], {})
    assert info.value.command == "RESIZE"
    assert str(info.value).startswith("[RESIZE] ")


def test_unknown_command_keeps_its_prefix_and_exposes_the_bare_message():
    with pytest.raises(UnknownCommandError) as info:
        registry.get("TRESHOLD")
    assert str(info.value).startswith("[PixLang] Unknown command: 'TRESHOLD'.")
    assert info.value.message.startswith("Unknown command: 'TRESHOLD'.")
