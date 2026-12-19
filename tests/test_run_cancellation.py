"""Commands that can run long learn about a cancelled run through the context."""
import threading

import pytest

from pixlang.commands import registry
from pixlang.commands.cancel import CANCEL_KEY, RunCancelled, cancel_event, check_cancel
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
