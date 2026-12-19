"""How a long-running command learns that its run was cancelled.

An embedder (the editor) that wants to stop a run puts a ``threading.Event``
into the execution context under :data:`CANCEL_KEY`; the executor checks it
between statements, and a command that can run for long checks it too.
"""
from __future__ import annotations

import threading
from typing import Mapping, Optional

CANCEL_KEY = "cancel"


class RunCancelled(RuntimeError):
    """The run was stopped from outside (time limit, Stop button)."""


def cancel_event(ctx: Optional[Mapping]) -> Optional[threading.Event]:
    """The run's cancel event, or ``None`` when the run cannot be cancelled."""
    return ctx.get(CANCEL_KEY) if ctx else None


def check_cancel(ctx: Optional[Mapping]) -> None:
    """Raise :class:`RunCancelled` when the run was cancelled; call it in long loops."""
    event = cancel_event(ctx)
    if event is not None and event.is_set():
        raise RunCancelled("Run cancelled (time limit reached)")
