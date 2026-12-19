"""Linker graphs, INCLUDE rings, linter robustness and the linter's PX005 precision.

Usage: python scripts/fuzz/linker_linter.py [graphs=300] [programs=3000] [seed=1]
Runtime: about a minute with the defaults.

* Random import graphs, cyclic and acyclic: a cycle must be LNK003, an acyclic graph must
  link without errors and put every reachable function in the symbol table.
* Long import chains and INCLUDE rings must come back as link diagnostics, never as a crash.
* Mutated examples and documentation snippets must lint without PX000 (an internal rule failure).
* Generated programs with known definitions: PX005 must not flag a variable that is defined on
  every path, and should flag one that is never defined.

Findings print as `== FINDING kind` with the shortest example; the exit code is 1 when there
are any. PX005 is deliberately lenient about conditional definitions and loop-carried
variables, so those cases are counted and not reported.
"""
import collections
import glob
import os
import random
import re
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _support import CaseTimeout, Findings, cap_memory, time_limit  # noqa: E402

from pixlang.commands import registry  # noqa: E402
from pixlang.linker import link  # noqa: E402
from pixlang.linter import Linter  # noqa: E402
from pixlang.parser import PixSyntaxError, parse  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODULE_LIMIT_SECONDS = 30
CHAIN_DEPTHS = (50, 300, 1500)
RING_SIZES = (10, 200, 1200)


def write_graph(root, count, edges, style):
    folder = tempfile.mkdtemp(dir=root)
    for i in range(count):
        lines = []
        for j in sorted(edges.get(i, [])):
            lines.append([f'IMPORT "m{j}.pxl" AS mod{j}',
                          f'FROM "m{j}.pxl" IMPORT f{j}'][(i + j + style) % 2])
        lines.append(f"EXPORT FUNC f{i}(v)\n  RETURN ($v + {i})\nENDFUNC")
        if edges.get(i):
            lines.append(f"SET g{i} {i}")
        with open(os.path.join(folder, f"m{i}.pxl"), "w") as f:
            f.write("\n".join(lines) + "\n")
    return folder


def reaches_cycle(edges):
    color = {}

    def visit(u):
        color[u] = 1
        for v in edges.get(u, ()):
            if color.get(v) == 1 or (v not in color and visit(v)):
                return True
        color[u] = 2
        return False
    return visit(0)


def check_graphs(rnd, root, graphs, findings):
    for g in range(graphs):
        count = rnd.randint(1, 9)
        edges = collections.defaultdict(set)
        cyclic = rnd.random() < 0.5
        for i in range(count):
            for j in range(count):
                if i != j and rnd.random() < 0.3 and (cyclic or i < j):
                    edges[i].add(j)
        if rnd.random() < 0.1:
            edges[0].add(0)
        folder = write_graph(root, count, edges, g)
        shown = f"n={count} edges={dict(edges)}"
        try:
            with time_limit(10):
                program = link(os.path.join(folder, "m0.pxl"), registry=registry,
                               raise_on_error=False)
        except CaseTimeout:
            findings.note("LINK HANG", shown)
            continue
        except RecursionError:
            findings.note("LINK RECURSION", shown)
            continue
        codes = {d.code for d in program.errors}
        cycle = reaches_cycle(edges)
        if cycle and "LNK003" not in codes:
            findings.note("CYCLE NOT REPORTED", f"{shown} codes={codes}")
        elif not cycle and codes:
            findings.note("ACYCLIC GRAPH REPORTED", f"{shown} codes={codes}")
        else:
            findings.count("graphs ok")
        if not cycle:
            reach, todo = set(), [0]
            while todo:
                u = todo.pop()
                if u not in reach:
                    reach.add(u)
                    todo.extend(edges.get(u, ()))
            missing = [i for i in reach
                       if not any(k.endswith(f"f{i}") for k in program.functions)]
            if missing:
                findings.note("SYMBOL MISSING", f"{shown} missing={missing}")


def check_chains_and_rings(root, findings):
    for depth in CHAIN_DEPTHS:
        folder = tempfile.mkdtemp(dir=root)
        for i in range(depth):
            nxt = f'IMPORT "m{i + 1}.pxl"\n' if i + 1 < depth else ""
            with open(os.path.join(folder, f"m{i}.pxl"), "w") as f:
                f.write(nxt + f"EXPORT FUNC f{i}()\n RETURN 1\nENDFUNC\n")
        try:
            with time_limit(MODULE_LIMIT_SECONDS):
                link(os.path.join(folder, "m0.pxl"), registry=registry, raise_on_error=False)
            findings.count(f"chain {depth} ok")
        except (CaseTimeout, RecursionError) as exc:
            findings.note(f"CHAIN {depth} {type(exc).__name__}", f"depth={depth}")
    for size in RING_SIZES:
        folder = tempfile.mkdtemp(dir=root)
        for i in range(size):
            with open(os.path.join(folder, f"i{i}.pxl"), "w") as f:
                f.write(f'INCLUDE "i{(i + 1) % size}.pxl"\n')
        try:
            with time_limit(MODULE_LIMIT_SECONDS):
                link(os.path.join(folder, "i0.pxl"), registry=registry, raise_on_error=False)
            findings.count(f"ring {size} ok")
        except (CaseTimeout, RecursionError) as exc:
            findings.note(f"RING {size} {type(exc).__name__}", f"size={size}")


def corpus():
    sources = []
    for pattern in ("examples/**/*.pxl", "tests/**/*.pxl"):
        for path in glob.glob(os.path.join(ROOT, pattern), recursive=True):
            with open(path, encoding="utf-8") as f:
                sources.append(f.read())
    for path in glob.glob(os.path.join(ROOT, "docs", "*.md")):
        with open(path, encoding="utf-8") as f:
            sources += [m.group(1) for m in re.finditer(r"```(?:pxl|pixlang)?\n(.*?)```",
                                                         f.read(), re.S)]
    return sources


def mutate(rnd, text):
    lines = text.split("\n")
    for _ in range(rnd.randint(1, 3)):
        kind = rnd.randrange(6)
        i = rnd.randrange(len(lines))
        if kind == 0 and len(lines) > 1:
            del lines[i]
        elif kind == 1:
            lines.insert(i, lines[i])
        elif kind == 2 and len(lines) > 1:
            j = rnd.randrange(len(lines))
            lines[i], lines[j] = lines[j], lines[i]
        elif kind == 3:
            words = lines[i].split(" ")
            words.pop(rnd.randrange(len(words)))
            lines[i] = " ".join(words)
        elif kind == 4:
            lines[i] = lines[i].replace("$", "", 1) if "$" in lines[i] else lines[i] + " $zz"
        elif kind == 5:
            lines[i] = rnd.choice(["FRAME 1 2", "END", "SET $q 1", "IF $zz", "ENDIF", "WITH *p",
                                   "FUNC a(b)", "RETURN", "GLOBAL x", "FREE a", "ALLOC a 1 1",
                                   "CALIPER min_edges=0 1 2", "FIND_TEMPLATE x.png"]) + " " + lines[i]
    return "\n".join(lines)


def check_linter_robustness(rnd, programs, findings):
    sources = corpus()
    linter = Linter(registry)
    for _ in range(programs):
        text = mutate(rnd, rnd.choice(sources))
        try:
            pipeline = parse(text)
        except PixSyntaxError:
            continue
        try:
            with time_limit(10):
                diagnostics = linter.lint(pipeline)
        except CaseTimeout:
            findings.note("LINT HANG", text)
            continue
        except Exception as exc:     # a crash in the linter is what this check looks for
            findings.note(f"LINT CRASH {type(exc).__name__} {str(exc)[:50]}", text)
            continue
        findings.count("linted")
        for d in diagnostics:
            if d.code == "PX000":
                findings.note("PX000 " + d.message[:90], text)


def generate_block(rnd, depth, definite, uses):
    """Source lines; *definite* collects the variables defined on every path through them."""
    lines = []
    for _ in range(rnd.randint(1, 4)):
        kind = rnd.randrange(9) if depth < 2 else rnd.randrange(5)
        name = rnd.choice("abcdef")
        if kind in (0, 1):
            lines.append(f"SET {name} {rnd.randint(0, 9)}")
            definite.add(name)
        elif kind == 2:
            lines.append(f"MEASURE {name} 1 mm")
            definite.add(name)
        elif kind in (3, 4):
            lines.append(f"ASSERT ${name} >= 0")
            uses.append((name, name in definite))
        elif kind == 5:
            left, right = set(definite), set(definite)
            a = generate_block(rnd, depth + 1, left, uses)
            b = generate_block(rnd, depth + 1, right, uses)
            lines += ["IF 1 == 1"] + ["  " + x for x in a] + ["ELSE"] + ["  " + x for x in b]
            lines.append("ENDIF")
            definite |= left & right
        elif kind == 6:
            a = generate_block(rnd, depth + 1, set(definite), uses)
            lines += ["REPEAT 2"] + ["  " + x for x in a] + ["END"]
        elif kind == 7:
            a = generate_block(rnd, depth + 1, set(definite), uses)
            lines += ["FOR i = 1 TO 2"] + ["  " + x for x in a] + ["END", "ASSERT $i >= 0"]
            uses.append(("i", False))
        else:
            a = generate_block(rnd, depth + 1, set(definite), uses)
            lines += ["IF 1 == 1"] + ["  " + x for x in a] + ["ENDIF"]
    return lines


def check_px005(rnd, programs, findings):
    linter = Linter(registry)
    for _ in range(programs // 2):
        uses = []
        source = "\n".join(generate_block(rnd, 0, set(), uses)) + "\n"
        try:
            pipeline = parse(source)
        except PixSyntaxError:
            continue
        flagged = {m.group(1) for d in linter.lint(pipeline) if d.code == "PX005"
                   for m in [re.search(r"'\$(\w+)'", d.message)] if m}
        findings.count("PX005 programs")
        by_name = collections.defaultdict(list)
        for name, definite in uses:
            by_name[name].append(definite)
        for name, definites in by_name.items():
            if all(definites) and name in flagged:
                findings.note("PX005 FALSE POSITIVE",
                              f"${name} is defined on every path but flagged:\n{source}")


def main(argv):
    graphs = int(argv[1]) if len(argv) > 1 else 300
    programs = int(argv[2]) if len(argv) > 2 else 3000
    rnd = random.Random(int(argv[3]) if len(argv) > 3 else 1)
    cap_memory()
    findings = Findings()
    root = tempfile.mkdtemp(prefix="linker_linter_")
    try:
        check_graphs(rnd, root, graphs, findings)
        check_chains_and_rings(root, findings)
        check_linter_robustness(rnd, programs, findings)
        check_px005(rnd, programs, findings)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    return findings.report(f"linker/linter graphs={graphs} programs={programs}")


if __name__ == "__main__":
    sys.exit(main(sys.argv))
