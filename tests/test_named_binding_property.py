"""Binding positional and named arguments follows one rule for every registered command."""
import random

import pytest

from pixlang.commands import ArgumentError, registry

TRIALS_PER_COMMAND = 25


def expected_binding(slots, positional, named):
    """The documented rule: positionals first, names fill the rest, gaps take defaults."""
    index = {s.name: k for k, s in enumerate(slots)}
    if any(name not in index for name in named):
        return ("error", "unknown")
    if any(index[name] < len(positional) for name in named):
        return ("error", "positional")
    last = max(index[name] for name in named)
    out = list(positional)
    for k in range(len(positional), len(slots)):
        slot = slots[k]
        if slot.name in named:
            out.append(named[slot.name])
        elif slot.required:
            return ("error", "missing")
        elif k < last:
            out.append(slot.default)
    return ("ok", out)


def draw_call(rnd, slots):
    count = rnd.randint(0, len(slots))
    positional = list(range(100, 100 + count))
    free = [s.name for s in slots[count:]]
    names = rnd.sample(free, rnd.randint(1, len(free))) if free else []
    if rnd.random() < 0.2:
        names.append(rnd.choice([s.name for s in slots]))      # may repeat a positional
    if rnd.random() < 0.1:
        names.append(f"nonexistent_{rnd.randint(0, 3)}")
    names = list(dict.fromkeys(names))
    rnd.shuffle(names)
    return positional, {name: 1000 + j for j, name in enumerate(names)}


def test_binding_matches_the_rule_for_every_command():
    rnd = random.Random(1)
    checked = 0
    for info in registry.list_info():
        if not info.slots:
            continue
        for _ in range(TRIALS_PER_COMMAND):
            positional, named = draw_call(rnd, info.slots)
            if not named:
                continue
            want = expected_binding(info.slots, positional, named)
            try:
                got = ("ok", registry.bind(info.name, positional, named))
            except ArgumentError as exc:
                got = ("error", str(exc))
                assert "Usage:" in got[1], (info.name, got[1])
            assert got[0] == want[0], (info.name, positional, named, want, got)
            if want[0] == "ok":
                assert got[1] == want[1], (info.name, positional, named)
            checked += 1
    assert checked > 50 * TRIALS_PER_COMMAND // 2


@pytest.mark.parametrize("info", [i for i in registry.list_info() if i.slots],
                         ids=lambda i: i.name)
def test_naming_every_parameter_in_any_order_binds_in_declared_order(info):
    names = [s.name for s in info.slots]
    shuffled = dict(zip(random.Random(7).sample(names, len(names)), range(len(names))))
    named = {name: f"v_{name}" for name in shuffled}
    assert registry.bind(info.name, [], named) == [f"v_{name}" for name in names]
