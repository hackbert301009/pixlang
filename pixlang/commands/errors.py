"""The error a command raises for bad arguments or unusable input."""
from __future__ import annotations


class CommandError(ValueError):
    """A command rejected its arguments or input; renders as ``[NAME] message``.

    It stays a ValueError so callers and plugins that catch ValueError keep
    working; ``command`` and ``message`` let the executor and tools read the
    parts without parsing the text.
    """

    def __init__(self, command: str, message: str) -> None:
        super().__init__(f"[{command}] {message}")
        self.command = command
        self.message = message

    def __reduce__(self):
        return (type(self), (self.command, self.message))
