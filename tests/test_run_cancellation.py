"""Commands that can run long learn about a cancelled run through the context."""
import threading

import numpy as np
import pytest
from helpers import run_command

from pixlang.commands import registry
from pixlang.commands.cancel import CANCEL_KEY, RunCancelled, cancel_event, check_cancel
from pixlang.commands.errors import CommandError
from pixlang.commands.limits import MAX_BLOBS
from pixlang.executor.capture import CapturingExecutor
from pixlang.parser import parse


def test_a_capturing_executor_publishes_its_cancel_event():
    event = threading.Event()
    ex = CapturingExecutor(registry=registry, cancel=event)
    assert ex.context[CANCEL_KEY] is event


def test_check_cancel_raises_only_once_the_event_is_set():
    ctx = {CANCEL_KEY: threading.Event()}
    check_cancel(ctx)
    ctx[CANCEL_KEY].set()
    with pytest.raises(RunCancelled):
        check_cancel(ctx)


@pytest.mark.parametrize("ctx", [None, {}, {"vars": {}}])
def test_a_run_that_cannot_be_cancelled_never_raises(ctx):
    assert cancel_event(ctx) is None
    check_cancel(ctx)


def test_a_command_seeing_the_event_stops_the_run():
    event = threading.Event()
    event.set()
    ex = CapturingExecutor(registry=registry, cancel=event)
    with pytest.raises(RunCancelled):
        ex.run(parse("ALLOC a 2 2\n"))


def _dots(count, side=4):
    """A mask with *count* separate one-pixel blobs."""
    mask = np.zeros((side * 100, side * 100), np.uint8)
    ys, xs = np.divmod(np.arange(count), 200)
    mask[ys * 2, xs * 2] = 255
    return mask


def test_blobs_above_the_cap_are_refused_before_any_per_blob_work():
    board = np.zeros((600, 600), np.uint8)
    board[::2, ::2] = 255                  # 90000 isolated pixels
    with pytest.raises(CommandError, match=f"limit of {MAX_BLOBS}"):
        run_command("BLOBS", board, 0, 0, "bright", 4)
    with pytest.raises(CommandError, match="limit"):
        run_command("CONNECTED_COMPONENTS", board, 4)


def test_blobs_poll_the_cancel_event():
    event = threading.Event()
    event.set()
    ctx = {"checkpoints": {}, "vars": {}, CANCEL_KEY: event}
    with pytest.raises(RunCancelled):
        run_command("BLOBS", _dots(300), 0, 0, "bright", 4, ctx=ctx)
