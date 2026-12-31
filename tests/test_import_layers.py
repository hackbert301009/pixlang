"""The pixlang subpackages form a layered, acyclic import graph.

An import counts wherever it appears (also inside functions, because a lazy
import is still a dependency) except under ``if TYPE_CHECKING:``. A package
may import its own layer or a lower one; imports inside one layer must not
form a cycle.
"""
from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "pixlang"

# The linker sits below the executor, not above it: Executor links the
# programs it runs, so the dependency points that way.
LAYERS = [
    {"_style", "memory"},                                   # leaf utilities
    {"display"},                                            # text forms of values
    {"parser", "config"},
    {"commands"},                                           # registry, image helpers, builtins
    {"linker", "linter", "plugins"},                        # plugins only need commands + config
    {"executor"},
    {"batch", "watcher", "testing"},
    {"editor"},
    {"cli"},
]
LEVEL = {name: i for i, layer in enumerate(LAYERS) for name in layer}

# Same-layer edges that exist today. Anything not listed here and not going
# to a strictly lower layer fails the test.
ALLOWED_SAME_LAYER = {
    ("linter", "linker"),     # the linter reuses the linker's symbol tables
    ("watcher", "batch"),     # watch mode re-runs batch pipelines
}


def _package(module_path: Path) -> str:
    rel = module_path.relative_to(ROOT)
    return rel.parts[0] if len(rel.parts) > 1 else rel.stem


def _runtime_imports(path: Path):
    """Yield the dotted names imported by *path*, skipping TYPE_CHECKING blocks."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    skipped = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and "TYPE_CHECKING" in ast.dump(node.test):
            skipped.update(id(n) for n in ast.walk(node))
    current = ["pixlang", *path.relative_to(ROOT).with_suffix("").parts]
    is_init = path.name == "__init__.py"
    if is_init:
        current = current[:-1]
    for node in ast.walk(tree):
        if id(node) in skipped:
            continue
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = current if is_init else current[:-1]
                base = base[: len(base) - (node.level - 1)]
                module = ".".join(base + ([node.module] if node.module else []))
            else:
                module = node.module or ""
            if module == "pixlang":
                for alias in node.names:
                    yield f"pixlang.{alias.name}"
            else:
                yield module


def _edges():
    edges: dict[tuple[str, str], list[str]] = {}
    for path in sorted(ROOT.rglob("*.py")):
        source = _package(path)
        if source == "__init__":
            continue                     # the root package is a facade over the rest
        for name in _runtime_imports(path):
            parts = name.split(".")
            if parts[0] != "pixlang" or len(parts) < 2:
                continue
            target = parts[1]
            if target != source and target in LEVEL:
                edges.setdefault((source, target), []).append(
                    f"{path.relative_to(ROOT.parent)} -> {name}")
    return edges


def test_every_package_has_a_layer():
    packages = {p.parent.name for p in ROOT.glob("*/__init__.py")}
    modules = {p.stem for p in ROOT.glob("*.py") if p.stem not in ("__init__",)}
    unknown = (packages | modules) - set(LEVEL)
    assert not unknown, f"add {sorted(unknown)} to LAYERS"


def test_no_import_goes_up_a_layer():
    bad = []
    for (source, target), where in _edges().items():
        if LEVEL[target] > LEVEL[source]:
            bad.append(f"{source} (layer {LEVEL[source]}) imports {target} "
                       f"(layer {LEVEL[target]}): {where[0]}")
        elif LEVEL[target] == LEVEL[source] and (source, target) not in ALLOWED_SAME_LAYER:
            bad.append(f"unlisted same-layer import {source} -> {target}: {where[0]}")
    assert not bad, "\n".join(bad)


def test_no_cycle_between_packages():
    graph: dict[str, set[str]] = {}
    for source, target in _edges():
        graph.setdefault(source, set()).add(target)

    def find_cycle(node, stack):
        if node in stack:
            return stack[stack.index(node):] + [node]
        for nxt in sorted(graph.get(node, ())):
            found = find_cycle(nxt, stack + [node])
            if found:
                return found
        return None

    for start in sorted(graph):
        cycle = find_cycle(start, [])
        assert not cycle, "import cycle: " + " -> ".join(cycle)
