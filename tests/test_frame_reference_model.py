"""FRAME, ROI, REPEAT, BREAK, CONTINUE and FUNC against a small reference interpreter.

Probe commands log the positions they receive and the crop they run on; the model
applies the documented rules in exact arithmetic. 300 seeded programs.
"""
import math
import random
from fractions import Fraction

import numpy as np
import pytest

from pixlang.commands import registry
from pixlang.commands.image import unwrap
from pixlang.executor import Executor
from pixlang.parser import PixRuntimeError, parse

PROGRAMS = 300
SIZE = 150
NUMBERS = [0, 1, -1, 3, 7, 10, 0.5, 1.5, 2.5, -0.5, -1.5, 100.43, 3.25,
           0.49999999999999994, 12.7, 20]

LOG = []


def make_registry():
    reg = registry.copy()

    @reg.register("MAKE_IMG", source="probe", points=())
    def make_img(image):
        img = np.zeros((SIZE, SIZE, 3), np.uint8)
        img[..., 0] = np.arange(SIZE)[None, :]
        img[..., 1] = np.arange(SIZE)[:, None]
        return img

    @reg.register("PI", source="probe", points=(("x", "y"),))
    def pi(image, x: int, y: int):
        LOG.append(("PI", x, y))
        return image

    @reg.register("PF", source="probe", points=(("x", "y"),))
    def pf(image, x: float, y: float):
        LOG.append(("PF", x, y))
        return image

    @reg.register("PS", source="probe", points=(("x", "y"),))
    def ps(image, x: int, y: int, w: int, h: int):
        LOG.append(("PS", x, y, w, h))
        return image

    @reg.register("PG", source="probe", points=(("x1", "y1"), ("x2", "y2")))
    def pg(image, x1: float, y1: float, x2: float, y2: float):
        LOG.append(("PG", x1, y1, x2, y2))
        return image

    @reg.register("PD", source="probe", points=(("x", "y"),))
    def pd(image, x: int = 7, y: int = 9):
        LOG.append(("PD", x, y))
        return image

    @reg.register("PN", source="probe", points=(("x", "y"),))
    def pn(image, x: int = None, y: int = None):
        LOG.append(("PN", x, y))
        return image

    @reg.register("PIMG", source="probe", points=())
    def pimg(image):
        a = unwrap(image)[0]
        LOG.append(("PIMG", int(a[0, 0, 0]), int(a[0, 0, 1]), a.shape[1], a.shape[0]))
        return image

    return reg


def whole(value):
    """Nearest whole pixel, halves up, rounded exactly."""
    return math.floor(Fraction(value) + Fraction(1, 2))


def generate(rnd, depth, in_loop, in_func):
    def number():
        return rnd.choice(NUMBERS) if rnd.random() < .7 else rnd.randint(-5, 15)

    out = []
    for _ in range(rnd.randint(1, 4)):
        kind = rnd.randrange(16 if depth < 3 else 8)
        if kind == 0:
            out.append(("PI", number(), number()))
        elif kind == 1:
            out.append(("PF", number(), number()))
        elif kind == 2:
            out.append(("PS", number(), number(), rnd.randint(1, 9), rnd.randint(1, 9)))
        elif kind == 3:
            out.append(("PG", number(), number(), number(), number()))
        elif kind == 4:
            out.append(("PD", rnd.choice([None, 4]), rnd.choice([None, 5])))
        elif kind == 5:
            out.append(("PN",))
        elif kind == 6:
            out.append(("PIMG",))
        elif kind == 7:
            out.append(("PE", number(), number()))
        elif kind in (8, 9, 10):
            out.append(("FRAME", number(), number(), generate(rnd, depth + 1, in_loop, in_func)))
        elif kind == 11:
            out.append(("ROI", rnd.randint(0, 20), rnd.randint(0, 20), rnd.randint(20, 90),
                        rnd.randint(20, 90), generate(rnd, depth + 1, in_loop, in_func)))
        elif kind == 12:
            out.append(("REPEAT", rnd.randint(0, 3), generate(rnd, depth + 1, True, in_func)))
        elif kind == 13 and in_loop:
            out.append(("SIGNAL", rnd.choice(["BREAK", "CONTINUE"]), rnd.randint(0, 2)))
        elif kind == 14 and not in_func:
            out.append(("CALL",))
        elif kind == 15 and in_func:
            out.append(("RETURN", rnd.randint(0, 1)))
    return out


def source_of(stmts, indent=""):
    lines = []
    for s in stmts:
        kind = s[0]
        if kind in ("PI", "PF", "PS", "PG"):
            lines.append(indent + kind + " " + " ".join(repr(v) for v in s[1:]))
        elif kind == "PD":
            if s[1] is not None or s[2] is None:
                lines.append(indent + "PD" + "".join(f" {v}" for v in s[1:] if v is not None))
            else:
                lines.append(indent + f"PD y={s[2]}")
        elif kind in ("PN", "PIMG"):
            lines.append(indent + kind)
        elif kind == "PE":
            lines.append(indent + f"PI ({s[1]!r} + 0) ({s[2]!r} * 1)")
        elif kind == "FRAME":
            lines += [indent + f"FRAME {s[1]!r} {s[2]!r}"] + source_of(s[3], indent + "  ")
            lines.append(indent + "END")
        elif kind == "ROI":
            lines += [indent + "ROI {} {} {} {}".format(*s[1:5])] + source_of(s[5], indent + "  ")
            lines.append(indent + "ROI_RESET")
        elif kind == "REPEAT":
            lines += [indent + f"REPEAT {s[1]}"] + source_of(s[2], indent + "  ")
            lines.append(indent + "END")
        elif kind == "SIGNAL":
            lines += [indent + f"IF $ITER == {s[2]}", indent + "  " + s[1], indent + "ENDIF"]
        elif kind == "CALL":
            lines.append(indent + "DOIT")
        elif kind == "RETURN":
            lines += [indent + f"IF {s[1]} == 1", indent + "  RETURN", indent + "ENDIF"]
    return lines


class Stop(Exception):
    """The reference reaches a statement the executor must refuse."""


class Break(Exception):
    pass


class Continue(Exception):
    pass


class Return(Exception):
    pass


def reference(program, function):
    log, origins, crop, iterations = [], [], [0, 0, SIZE, SIZE], []

    def offset():
        return (origins[-1][0], origins[-1][1]) if origins else (0.0, 0.0)

    def whole_args(x, y):
        if any(isinstance(v, float) and not float(v).is_integer() for v in (x, y)):
            raise Stop()

    def run(stmts):
        for s in stmts:
            kind = s[0]
            ox, oy = offset()
            if kind in ("PI", "PE"):
                whole_args(s[1], s[2])
                log.append(("PI", int(s[1]) + whole(ox), int(s[2]) + whole(oy)))
            elif kind == "PF":
                log.append(("PF", s[1] + ox, s[2] + oy))
            elif kind == "PS":
                whole_args(s[1], s[2])
                log.append(("PS", int(s[1]) + whole(ox), int(s[2]) + whole(oy), s[3], s[4]))
            elif kind == "PG":
                log.append(("PG",) + tuple(v + (ox if i % 2 == 0 else oy)
                                           for i, v in enumerate(s[1:])))
            elif kind == "PD":
                x = 7 if s[1] is None else s[1]
                y = 9 if s[2] is None else s[2]
                log.append(("PD", x + whole(ox), y + whole(oy)))
            elif kind == "PN":
                log.append(("PN", None, None))
            elif kind == "PIMG":
                log.append(("PIMG", crop[0], crop[1], crop[2], crop[3]))
            elif kind == "FRAME":
                origins.append((ox + s[1], oy + s[2]))
                try:
                    run(s[3])
                finally:
                    origins.pop()
            elif kind == "ROI":
                x, y = s[1] + whole(ox), s[2] + whole(oy)
                x1, y1 = max(0, x), max(0, y)
                x2, y2 = min(crop[2], x + s[3]), min(crop[3], y + s[4])
                if x2 <= x1 or y2 <= y1:
                    raise Stop()
                saved = list(crop)
                crop[:] = [saved[0] + x1, saved[1] + y1, x2 - x1, y2 - y1]
                origins.append((0.0, 0.0))
                try:
                    run(s[5])
                finally:
                    origins.pop()
                    crop[:] = saved
            elif kind == "REPEAT":
                for i in range(s[1]):
                    iterations.append(i)
                    try:
                        run(s[2])
                    except Break:
                        break
                    except Continue:
                        continue
                    finally:
                        iterations.pop()
            elif kind == "SIGNAL":
                if iterations and iterations[-1] == s[2]:
                    raise Break() if s[1] == "BREAK" else Continue()
            elif kind == "CALL":
                try:
                    run(function)
                except Return:
                    pass
            elif kind == "RETURN" and s[1] == 1:
                raise Return()

    try:
        run(program)
    except Stop:
        return log, True
    return log, False


def same_log(got, expected):
    if len(got) != len(expected):
        return False
    for g, e in zip(got, expected):
        if len(g) != len(e) or g[0] != e[0]:
            return False
        for u, v in zip(g[1:], e[1:]):
            if isinstance(u, float) or isinstance(v, float):
                if not math.isclose(u, v, rel_tol=1e-12, abs_tol=1e-12):
                    return False
            elif u != v:
                return False
    return True


def test_programs_match_the_reference_model():
    reg = make_registry()
    rnd = random.Random(1)
    verified = 0
    for _ in range(PROGRAMS):
        function = generate(rnd, 1, False, True)
        main = generate(rnd, 0, False, False)
        source = ("MAKE_IMG\nFUNC DOIT()\n" + "\n".join(source_of(function, "  "))
                  + "\nENDFUNC\n" + "\n".join(source_of(main)) + "\n")
        LOG.clear()
        ex = Executor(reg)
        error = None
        try:
            ex.run(parse(source))
        except PixRuntimeError as exc:
            error = exc
        expected, stops = reference(main, function)
        assert ex.origins.entries == (), source
        assert same_log(list(LOG), expected), source
        assert (error is not None) == stops, source
        verified += 1
    assert verified == PROGRAMS


def test_break_inside_roi_leaves_the_whole_image():
    reg = make_registry()
    LOG.clear()
    source = ("MAKE_IMG\nREPEAT 1\n ROI 10 10 20 20\n  BREAK\n ROI_RESET\nEND\nPIMG\n")
    Executor(reg).run(parse(source))
    assert LOG == [("PIMG", 0, 0, SIZE, SIZE)]


@pytest.mark.parametrize("signal", ["CONTINUE", "BREAK"])
def test_signal_in_nested_roi_and_frame_restores_every_level(signal):
    reg = make_registry()
    LOG.clear()
    source = ("MAKE_IMG\nREPEAT 2\n FRAME 3 4\n  ROI 5 5 60 60\n   ROI 2 2 20 20\n"
              f"    {signal}\n   ROI_RESET\n  ROI_RESET\n  PI 1 1\n END\nEND\nPIMG\nPI 1 1\n")
    Executor(reg).run(parse(source))
    assert LOG[-2:] == [("PIMG", 0, 0, SIZE, SIZE), ("PI", 1, 1)]
