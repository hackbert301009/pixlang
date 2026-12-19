"""Who may run a pipeline right now, and where a run's output goes."""
from __future__ import annotations

import contextlib
import sys
import threading
import time
from typing import Any, Callable, Iterator, List, Optional, Tuple

# A worker stuck in a native call cannot be killed from Python. This many may
# be abandoned within STUCK_FORGIVE_S; more and new runs wait until the oldest
# has aged out (the thread may well finish in the meantime).
MAX_STUCK_RUNS = 3
STUCK_FORGIVE_S = 300.0
# Workers still alive after STUCK_FORGIVE_S no longer count against the budget
# above, but each may hold a core and memory, so this many alive at once is
# the point where only a restart helps.
MAX_LIVE_ABANDONED = 12
CANCEL_GRACE_S = 1.0     # how long a cancelled worker gets to unwind at its next statement
MAX_STDOUT_CHARS = 256 * 1024


class RunBlocked(RuntimeError):
    """Earlier runs are wedged and no new one is accepted."""


class RunTicket:
    def __init__(self, gate: RunGate) -> None:
        self._gate = gate
        self._held = True
        self._mutex = threading.Lock()

    def release(self) -> None:
        """Give the gate back; safe to call again after :meth:`abandon`."""
        with self._mutex:
            if not self._held:
                return
            self._held = False
        self._gate._lock.release()

    def abandon(self, worker: threading.Thread) -> None:
        """Stop waiting for *worker*: free the gate and remember the thread."""
        self._gate._stuck.append((worker, self._gate._clock()))
        self.release()


class RunGate:
    """One pipeline at a time.

    A worker that outlives its deadline holds nothing the next run needs (runs
    share no process state), so its ticket may be abandoned instead of
    leaving every later run waiting on a lock nobody will release.
    """

    def __init__(self, max_stuck: int = MAX_STUCK_RUNS, grace: float = CANCEL_GRACE_S, *,
                 forgive_after: float = STUCK_FORGIVE_S, max_alive: int = MAX_LIVE_ABANDONED,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.grace = grace
        self._lock = threading.Lock()
        self._stuck: List[Tuple[threading.Thread, float]] = []     # worker, when abandoned
        self._max_stuck = max_stuck
        self._forgive_after = forgive_after
        self._max_alive = max_alive
        self._clock = clock

    @property
    def stuck(self) -> int:
        """Abandoned workers that are still running."""
        self._stuck = [(t, at) for t, at in self._stuck if t.is_alive()]
        return len(self._stuck)

    def acquire(self, timeout: float) -> Optional[RunTicket]:
        """A ticket, or ``None`` when another run is still going."""
        alive = self.stuck
        if alive >= self._max_alive:
            raise RunBlocked(
                f"{alive} earlier runs are stuck in a native call and cannot be stopped; "
                "restart the editor to clear them")
        now = self._clock()
        ages = sorted((now - at for _, at in self._stuck), reverse=True)     # oldest first
        recent = [age for age in ages if age < self._forgive_after]
        if len(recent) >= self._max_stuck:
            # the run that ages out first frees a place in the budget
            frees_in = self._forgive_after - recent[len(recent) - self._max_stuck]
            raise RunBlocked(
                f"{len(recent)} earlier runs are stuck in a native call and cannot be stopped; "
                f"new runs are accepted again in {max(1, round(frees_in))} s, or restart the "
                "editor to clear them now")
        if not self._lock.acquire(timeout=timeout):
            return None
        return RunTicket(self)


class ThreadStdout:
    """``sys.stdout`` stand-in: the owning thread's output goes to *buf*,
    everything else still reaches the real stream."""

    def __init__(self, buf: Any, tid: int, fallback: Any, limit: int = MAX_STDOUT_CHARS) -> None:
        self._buf, self._tid, self._fallback, self._limit = buf, tid, fallback, limit

    def write(self, s: str) -> int:
        if threading.get_ident() == self._tid:
            if self._buf.tell() < self._limit:
                self._buf.write(s)
            return len(s)
        return self._fallback.write(s)

    def flush(self) -> None:
        with contextlib.suppress(OSError, ValueError):
            self._fallback.flush()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._fallback, name)


@contextlib.contextmanager
def capture_thread_stdout(buf: Any) -> Iterator[None]:
    """Capture what the calling thread prints without silencing other threads
    (``contextlib.redirect_stdout`` swallows everyone's output)."""
    previous = sys.stdout
    proxy = ThreadStdout(buf, threading.get_ident(), previous)
    sys.stdout = proxy  # type: ignore[assignment]
    try:
        yield
    finally:
        if sys.stdout is proxy:
            sys.stdout = previous
