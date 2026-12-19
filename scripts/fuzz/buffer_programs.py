"""Random buffer and pointer programs: only PixRuntimeError, PixAssertionError or
PixSyntaxError may escape a statement, with no hang, no memory bomb and no native crash.

Usage: python scripts/fuzz/buffer_programs.py [programs=20000] [seed=1]

Each batch of 500 programs runs in a child process so that a crash of the process
(a signal) is reported instead of ending the run. Every statement runs on its own
under a 10 second alarm and a 2 GiB address-space cap.
"""
import json
import os
import random
import subprocess
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _support import CaseTimeout, Findings, cap_memory, time_limit  # noqa: E402

from pixlang.commands import registry  # noqa: E402
from pixlang.executor import Executor  # noqa: E402
from pixlang.parser import PixAssertionError, PixRuntimeError, PixSyntaxError, parse  # noqa: E402

BATCH = 500
NAMES = ["a", "b", "c"]
POINTERS = ["p", "q", "r"]
DTYPES = ["u8", "i8", "u16", "i16", "i32", "u32", "f32", "f64"]
VALUES = ["0", "1", "-1", "255", "256", "-129", "65536", "2147483648", "4294967296",
          "9223372036854775808", "18446744073709551616", "-9223372036854775809", "0.5", "-1.5",
          "1e30", "-1e30", "(1e400 - 1e400)", "1e400", "-1e400", "true", "false", '"x"', "$v",
          "a", "b", "p", "*p", "a[0, 0]", "(a & 15)", "(a + 1)", "(b | a)", "len(a)", "_"]


def index(r):
    return r.choice(["0", "1", "2", "3", "-1", "-2", "-4", "-100", "100", "4294967296",
                     "-9223372036854775809", "1.5", "true", '"a"', "$v", "a[0,0]", "len(a)"])


def slice_text(r):
    parts = [r.choice(["", "0", "1", "2", "-1", "-3", "100", "-100", "9223372036854775808",
                       "1.5", "$v"]) for _ in range(r.choice([2, 2, 3]))]
    return ":".join(parts)


def indices(r):
    count = r.choice([0, 1, 1, 2, 2, 3, 4])
    return ", ".join(r.choice([index(r), slice_text(r), slice_text(r), ":"]) for _ in range(count))


def statement(r):
    kind = r.randrange(30)
    n, m, ptr = r.choice(NAMES), r.choice(NAMES), r.choice(POINTERS)
    if kind == 0:
        return "ALLOC {} {} {} {} {} {}".format(
            n, r.choice(["1", "2", "3", "5", "0", "-1", "16", "100000000", "1.5", "$v"]),
            r.choice(["1", "2", "4", "0"]), r.choice(["", "1", "3", "4"]),
            r.choice(["", "u8", "i16", "f32", "u32", "f64", "i8", "u16", "i32"]),
            r.choice(VALUES[:20] + [""]))
    if kind == 1:
        return f"ALLOC {n} 4 3 {r.choice(['1', '3'])} {r.choice(DTYPES)}"
    if kind == 2:
        source = r.choice(["", f"({m})", f"({m} + 1)", f"{m}[{indices(r)}]", f"*{ptr}",
                           f"CAST({m}, {r.choice(DTYPES)})", f"{m} AS {r.choice(DTYPES)}", "$v", "1"])
        return f"BUF {n} {source}"
    if kind == 3:
        return "FREE " + ", ".join(r.sample(NAMES, r.randint(1, 2)))
    if kind in (4, 5, 6):
        return f"SET {n}[{indices(r)}] {r.choice(VALUES)}"
    if kind == 7:
        return f"SET *{ptr} {r.choice(VALUES)}"
    if kind in (8, 9):
        return f"SET {ptr} &{r.choice(NAMES + POINTERS)}[{indices(r)}]"
    if kind == 10:
        return f"SET {ptr} &{r.choice(NAMES + POINTERS)}"
    if kind in (11, 12):
        return f"SET v {r.choice(NAMES + POINTERS)}[{indices(r)}]"
    if kind == 13:
        return f"SET v *{ptr}"
    if kind in (14, 15, 16):
        left = r.choice(NAMES + ["*" + ptr, "3", "-1", "2.5"])
        right = r.choice(NAMES + ["*" + ptr, "1", "-1", "300", "0", "0.5", "true"])
        op = r.choice(["+", "-", "*", "/", "//", "%", "&", "|", "^", "<<", ">>", "==", "<", ">="])
        return f"SET {r.choice(['v', n])} ({left} {op} {right})"
    if kind == 17:
        return f"SET {r.choice(['v', n])} {r.choice(NAMES + ['*' + ptr, ptr])} AS {r.choice(DTYPES)}"
    if kind == 18:
        dtype = r.choice(DTYPES + ["i64", "bool", "x"])
        return f"SET {r.choice(['v', n])} CAST({r.choice(NAMES + VALUES[:20])}, {dtype})"
    if kind == 19:
        return f"USE {r.choice(NAMES + ['$v', '1'])}"
    if kind == 20:
        body = r.choice(["SET _ (_ + 1)", "GRAYSCALE", "BLUR 3", "RESIZE 2 2", "SET *p 1", "FREE a",
                         "ALLOC a 2 2", "SET _ CAST(_, u8)", "BREAK", "RETURN"])
        return f"WITH {r.choice(['*' + ptr, ptr, n])}\n  {body}\nEND"
    if kind == 21:
        attr = r.choice(["width", "height", "channels", "dtype", "nbytes", "stride", "itemsize",
                         "size", "ndim", "shape", "addr", "offset", "foo"])
        return f"SET v {r.choice(NAMES + POINTERS)}.{attr}"
    if kind == 22:
        function = r.choice(["sum", "mean", "any", "all", "copy", "min", "max", "abs", "sqrt",
                             "floor", "round", "int", "float", "str", "len", "hex", "bin",
                             "clamp", "SIZEOF", "ZEROS"])
        args = ", ".join(r.choice(NAMES + VALUES[:14]) for _ in range(r.randint(0, 3)))
        return f"SET v {function}({args})"
    if kind == 23:
        return "SET v ZEROS({}, {}, {}, {})".format(
            r.choice(["0", "1", "3", "-1", "100000", "1.5"]), r.choice(["1", "4", "0"]),
            r.choice(["1", "3", "0"]), r.choice(DTYPES + ["x"]))
    if kind == 24:
        return f"SET v {r.choice(VALUES)}"
    if kind == 25:
        return f"SET _ {r.choice(NAMES + ['$v', '*' + ptr])}"
    if kind == 26:
        return f"REPEAT {r.choice(['2', '3', '0'])}\n  {statement(r)}\nEND"
    if kind == 27:
        return f"SET {n}[{indices(r)}] {m}[{indices(r)}]"
    if kind == 28:
        return f"SET {n}[{indices(r)}] ({m}[{indices(r)}])"
    return f"ASSERT any({n})"


def program(r):
    prelude = ["ALLOC a 4 3 3 u8 7", "ALLOC b 4 3 1 i16 -2", "ALLOC c 8 8 1 f32 0.5", "SET v 1",
               "SET p &a[0:2, 1:3]", "SET q &b", "SET r &c[1, :]"]
    return prelude + [statement(r) for _ in range(r.randint(8, 25))]


def worker(seed, count):
    cap_memory()
    r = random.Random(seed)
    out = []
    for _ in range(count):
        executor = Executor(registry)
        log = []
        for text in program(r):
            log.append(text)
            try:
                with time_limit(10):
                    executor.run(parse(text + "\n"))
                out.append(("ok", None))
            except (PixRuntimeError, PixAssertionError, PixSyntaxError) as exc:
                out.append(("pix", None))
                if isinstance(exc, PixRuntimeError) and "MemoryError" in str(exc):
                    out.append(("MEMORY (wrapped)", "\n".join(log)))
            except CaseTimeout:
                out.append(("TIMEOUT", "\n".join(log)))
                break
            except MemoryError:
                out.append(("MEMORY (uncaught)", "\n".join(log)))
                break
            except Exception as exc:     # any other exception is a bug this script exists to find
                where = traceback.extract_tb(exc.__traceback__)[-1]
                kind = f"LEAK {type(exc).__name__}: {str(exc)[:70]} @ {where.filename}:{where.lineno}"
                out.append((kind, "\n".join(log)))
    print(json.dumps(out))


def main(argv):
    programs = int(argv[1]) if len(argv) > 1 else 20000
    seed = int(argv[2]) if len(argv) > 2 else 1
    findings = Findings()
    for start in range(0, programs, BATCH):
        batch_seed = seed * 1000003 + start
        count = min(BATCH, programs - start)
        done = subprocess.run(
            [sys.executable, __file__, "worker", str(batch_seed), str(count)],
            capture_output=True, text=True, timeout=1800)
        if done.returncode != 0:
            findings.note(f"NATIVE CRASH rc={done.returncode}",
                          f"batch seed {batch_seed}\n{done.stderr[-400:]}")
            continue
        for kind, source in json.loads(done.stdout.strip().splitlines()[-1]):
            findings.count("LEAK" if kind.startswith("LEAK") else kind)
            if source is not None:
                findings.note(kind[:110], source)
    return findings.report(f"buffer programs={programs} seed={seed}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        worker(int(sys.argv[2]), int(sys.argv[3]))
    else:
        sys.exit(main(sys.argv))
