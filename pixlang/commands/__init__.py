# pixlang/commands/__init__.py
from pixlang.batch import register_batch_commands

from . import blobs, builtin, lowlevel, metrology, ml
from .registry import (
    ArgumentError,
    CommandInfo,
    CommandRegistry,
    ConflictError,
    UnknownCommandError,
)

registry = CommandRegistry()
builtin.register_all(registry)
builtin.register_v03(registry)
builtin.register_v04(registry)
lowlevel.register_v05(registry)
blobs.register_blobs(registry)
metrology.register(registry)
ml.register(registry)
register_batch_commands(registry)

__all__ = [
    "registry", "CommandRegistry", "CommandInfo", "ConflictError",
    "UnknownCommandError", "ArgumentError",
]
