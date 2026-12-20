"""Rotated FRAMEs against a reference model that composes 2x3 affine matrices.

Probe commands log the positions they receive. The model places every frame
with matrix products (parent * translate * rotate), where the executor adds
an angle and turns the offset, so the two only agree if the executor's
bookkeeping is right. Programs with quarter-turn angles are checked in exact
arithmetic, the others to 1e-9. 300 seeded programs.
"""
import math
import random
from fractions import Fraction

import pytest

from pixlang.commands import registry
from pixlang.executor import Executor
from pixlang.parser import PixRuntimeError, parse

PROGRAMS = 300
SIZE = 150
NUMBERS = [0, 1, -1, 3, 7, 10, 0.5, 1.5, 2.5, -0.5, 100.43, 3.25, 12.7, 20, -8]
SQUARE_ANGLES = [0, 90, 180, 270, -90, 360, 0, 0]
FREE_ANGLES = [0, 30, -45, 12.5, 90, 137.2, -30, 180, 0]
NEGLIGIBLE = 1e-9

LOG = []


def make_registry():
    reg = registry.copy()

    @reg.register("MAKE_IMG", source="probe", points=())
    def make_img(image):
        import numpy as np
        return np.zeros((SIZE, SIZE, 3), np.uint8)

    @reg.register("PF", source="probe", points=(("x", "y"),), rotation="points")
    def pf(image, x: float, y: float):
        LOG.append(("PF", x, y))
        return image

    @reg.register("PI", source="probe", points=(("x", "y"),), rotation="points")
    def pi(image, x: int, y: int):
        LOG.append(("PI", x, y))
        return image

    @reg.register("PG", source="probe", points=(("x1", "y1"), ("x2", "y2")), rotation="points")
    def pg(image, x1: float, y1: float, x2: float, y2: float):
        LOG.append(("PG", x1, y1, x2, y2))
        return image

    @reg.register("PS", source="probe", points=(("x", "y"),))
    def ps(image, x: int, y: int, w: int, h: int):
        LOG.append(("PS", x, y, w, h))
        return image

    return reg


def generate(rnd, angles, depth, in_func):
    def number():
        return rnd.choice(NUMBERS) if rnd.random() < .7 else rnd.randint(-5, 15)

    out = []
    for _ in range(rnd.randint(1, 4)):
        kind = rnd.randrange(12 if depth < 3 else 5)
        if kind == 0:
            out.append(("PF", number(), number()))
        elif kind == 1:
            out.append(("PI", rnd.randint(-9, 25), rnd.randint(-9, 25)))
        elif kind == 2:
            out.append(("PG", number(), number(), number(), number()))
        elif kind == 3:
            out.append(("PS", rnd.randint(-9, 25), rnd.randint(-9, 25), rnd.randint(1, 9), rnd.randint(1, 9)))
        elif kind == 4 and not in_func:
            out.append(("CALL",))
        elif kind in (5, 6, 7, 8):
            out.append(("FRAME", number(), number(), rnd.choice(angles),
                        generate(rnd, angles, depth + 1, in_func)))
        elif kind == 9:
            out.append(("ROI", rnd.randint(0, 20), rnd.randint(0, 20), rnd.randint(20, 90),
                        rnd.randint(20, 90), generate(rnd, angles, depth + 1, in_func)))
    return out


def source_of(stmts, indent=""):
    lines = []
    for s in stmts:
        kind = s[0]
        if kind in ("PF", "PI", "PG", "PS"):
            lines.append(indent + kind + " " + " ".join(repr(v) for v in s[1:]))
        elif kind == "FRAME":
            head = f"FRAME {s[1]!r} {s[2]!r}" + (f" angle={s[3]!r}" if s[3] else "")
            lines += [indent + head] + source_of(s[4], indent + "  ") + [indent + "END"]
        elif kind == "ROI":
            lines += [indent + "ROI {} {} {} {}".format(*s[1:5])] + source_of(s[5], indent + "  ")
            lines.append(indent + "ROI_RESET")
        elif kind == "CALL":
            lines.append(indent + "DOIT")
    return lines


class Refused(Exception):
    """The reference reaches a statement the executor must refuse."""


def whole(value):
    return math.floor(Fraction(value) + Fraction(1, 2))


def quarter_turn(angle):
    """cos, sin of a multiple of 90 degrees as exact ints, else None."""
    if angle % 90:
        return None
    return {0: (1, 0), 1: (0, 1), 2: (-1, 0), 3: (0, -1)}[int(angle // 90) % 4]


def rotation(angle):
    exact = quarter_turn(angle)
    if exact is not None:
        return exact
    return math.cos(math.radians(angle)), math.sin(math.radians(angle))


def compose(parent, x, y, angle):
    """parent * translate(x, y) * rotate(angle) as ((a, b, tx), (c, d, ty))."""
    (a, b, tx), (c, d, ty) = parent
    cos, sin = rotation(angle)
    translated = ((a, b, a * x + b * y + tx), (c, d, c * x + d * y + ty))
    (a, b, tx), (c, d, ty) = translated
    return ((a * cos + b * sin, -a * sin + b * cos, tx),
            (c * cos + d * sin, -c * sin + d * cos, ty))


def apply(matrix, x, y):
    (a, b, tx), (c, d, ty) = matrix
    return a * x + b * y + tx, c * x + d * y + ty


def turned(matrix):
    (a, b, _), (c, _d, _) = matrix
    return abs(math.degrees(math.atan2(c, a))) > NEGLIGIBLE


IDENTITY = ((1, 0, 0), (0, 1, 0))


def reference(program, function, exact):
    log = []
    stack = [IDENTITY]
    in_frame = [False]
    crop = [SIZE, SIZE]

    def number(v):
        return Fraction(v) if exact else float(v)

    def run(stmts):
        for s in stmts:
            kind = s[0]
            m = stack[-1]
            if kind == "PF":
                x, y = apply(m, number(s[1]), number(s[2]))
                log.append(("PF", x, y))
            elif kind == "PI":
                x, y = apply(m, s[1], s[2])
                log.append(("PI", whole(x), whole(y)))
            elif kind == "PG":
                a = apply(m, number(s[1]), number(s[2]))
                b = apply(m, number(s[3]), number(s[4]))
                log.append(("PG", a[0], a[1], b[0], b[1]))
            elif kind == "PS":
                if in_frame[-1] and turned(m):
                    raise Refused()
                x, y = apply(m, s[1], s[2]) if in_frame[-1] else (s[1], s[2])
                log.append(("PS", whole(x), whole(y), s[3], s[4]))
            elif kind == "FRAME":
                inner = compose(m, number(s[1]), number(s[2]), s[3])
                stack.append(inner)
                in_frame.append(True)
                try:
                    run(s[4])
                finally:
                    stack.pop()
                    in_frame.pop()
            elif kind == "ROI":
                if in_frame[-1] and turned(m):
                    raise Refused()
                x, y = apply(m, s[1], s[2]) if in_frame[-1] else (s[1], s[2])
                x, y = whole(x), whole(y)
                x1, y1 = max(0, x), max(0, y)
                x2, y2 = min(crop[0], x + s[3]), min(crop[1], y + s[4])
                if x2 <= x1 or y2 <= y1:
                    raise Refused()
                saved = list(crop)
                crop[:] = [x2 - x1, y2 - y1]
                stack.append(IDENTITY)
                in_frame.append(False)
                try:
                    run(s[5])
                finally:
                    stack.pop()
                    in_frame.pop()
                    crop[:] = saved
            elif kind == "CALL":
                run(function)

    try:
        run(program)
    except Refused:
        return log, True
    return log, False


def same_log(got, expected, exact):
    if len(got) != len(expected):
        return False
    for g, e in zip(got, expected):
        if len(g) != len(e) or g[0] != e[0]:
            return False
        for u, v in zip(g[1:], e[1:]):
            if g[0] in ("PI", "PS"):
                # a half-pixel tie can fall either way unless the arithmetic is exact
                if abs(u - v) > (0 if exact else 1):
                    return False
            elif not math.isclose(u, float(v), rel_tol=1e-9, abs_tol=1e-9):
                return False
    return True


@pytest.mark.parametrize("exact", [True, False], ids=["quarter-turns", "any-angle"])
def test_programs_match_the_reference_model(exact):
    reg = make_registry()
    rnd = random.Random(7 if exact else 8)
    angles = SQUARE_ANGLES if exact else FREE_ANGLES
    refused = ran = 0
    for _ in range(PROGRAMS):
        function = generate(rnd, angles, 1, True)
        main = generate(rnd, angles, 0, False)
        source = ("MAKE_IMG\nFUNC DOIT()\n" + "\n".join(source_of(function, "  "))
                  + "\nENDFUNC\n" + "\n".join(source_of(main)) + "\n")
        LOG.clear()
        ex = Executor(reg)
        error = None
        try:
            ex.run(parse(source))
        except PixRuntimeError as exc:
            error = exc
        expected, stops = reference(main, function, exact)
        assert ex.origins.entries == (), source
        assert (error is not None) == stops, source
        assert same_log(list(LOG), expected, exact), source
        refused += stops
        ran += not stops
    assert ran > PROGRAMS // 3 and refused > 10      # both outcomes are exercised
