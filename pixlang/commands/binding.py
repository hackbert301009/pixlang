"""Match the ``name=value`` arguments of a call to the parameters of what is called."""
from __future__ import annotations

import difflib
from dataclasses import dataclass
from typing import Any, List, Mapping, Optional, Sequence


class ArgumentError(TypeError):
    """Wrong number of arguments or an argument that cannot be coerced.

    ``argument`` is the name of the named argument at fault, when one is.
    """

    def __init__(self, msg: str = "", argument: Optional[str] = None):
        super().__init__(msg)
        self.argument = argument


@dataclass(frozen=True)
class ParamSlot:
    name: str
    required: bool = True
    default: Any = None


def bind_arguments(owner: str, slots: Sequence[ParamSlot], positional: Sequence[Any],
                   named: Mapping[str, Any], usage: str) -> List[Any]:
    """Positional values followed by the named ones, in parameter order.

    Parameters skipped on the way to a named one take their default. Trailing
    optional parameters nobody named stay off the list, so the caller's own
    arity check sees what the pipeline wrote. Without named arguments the
    positional values come back untouched.
    """
    out = list(positional)
    if not named:
        return out
    index = {slot.name: i for i, slot in enumerate(slots)}

    def fail(message: str, argument: Optional[str] = None) -> ArgumentError:
        return ArgumentError(f"[{owner}] {message}\n  Usage: {usage}", argument)

    for key in named:
        if key not in index:
            close = difflib.get_close_matches(key, list(index), n=3, cutoff=0.6)
            hint = f" Did you mean: {', '.join(close)}?" if close else ""
            raise fail(f"unknown argument '{key}'.{hint}", key)
        if index[key] < len(positional):
            raise fail(f"argument '{key}' is already given as positional argument "
                       f"{index[key] + 1}", key)
    last = max(index[key] for key in named)
    for i in range(len(positional), len(slots)):
        slot = slots[i]
        if slot.name in named:
            out.append(named[slot.name])
        elif slot.required:
            raise fail(f"missing required argument '{slot.name}'")
        elif i < last:
            out.append(slot.default)
    return out
