"""Helpers shared by the nightly fuzz scripts: a per-case alarm and a memory cap."""
import resource
import signal
from contextlib import contextmanager

MEMORY_LIMIT = 2 * 1024 ** 3


class CaseTimeout(BaseException):
    """Derives from BaseException so a broad except inside a case cannot swallow it."""


def cap_memory(limit=MEMORY_LIMIT):
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))


def _alarm(_signum, _frame):
    raise CaseTimeout()


@contextmanager
def time_limit(seconds):
    signal.signal(signal.SIGALRM, _alarm)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


class Findings:
    """Counts every event and keeps the shortest example of each kind of finding."""

    def __init__(self):
        self.counts = {}
        self.examples = {}

    def count(self, kind):
        self.counts[kind] = self.counts.get(kind, 0) + 1

    def note(self, kind, example):
        self.count(kind)
        if kind not in self.examples or len(example) < len(self.examples[kind]):
            self.examples[kind] = example

    def report(self, title):
        print(title, dict(sorted(self.counts.items())))
        for kind, example in self.examples.items():
            print(f"\n== FINDING {kind}\n{example[:1500]}")
        return 1 if self.examples else 0
