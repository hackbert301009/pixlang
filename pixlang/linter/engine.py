"""
PixLang Linter

Analyses a parsed Pipeline AST and returns a list of Diagnostics.
Each rule is a small function registered with @_rule.

Built-in rules:
  PX000  WARNING — internal lint error (a rule crashed; reported, not hidden)
  PX001  ERROR   — pipeline does not start with LOAD / LOAD_GLOB / USE / INCLUDE
  PX002  WARNING — SAVE / SAVE_EACH missing (output never written)
  PX003  WARNING — FIND_CONTOURS not followed by a draw command
  PX004  ERROR   — OVERLAY / BLEND / COMPARE use a checkpoint not created yet
         WARNING — checkpoint created on only some paths (one IF branch, a loop that may not run)
  PX005  ERROR   — variable used before it is defined (order-aware)
         WARNING — variable defined on only some paths (one IF branch, a loop that may not run)
  PX006  INFO    — repeated identical command (possible copy-paste)
  PX007  WARNING — RESIZE used after a filtering step (unusual order)
  PX008  ERROR   — REPEAT with a negative / non-integer literal count
         WARNING — REPEAT 0 (body never runs)
  PX009  INFO    — pipeline has no commands
  PX010  INFO    — THRESHOLD on an image that may still be colour
  PX011  ERROR   — command name is not a FUNC and not in the registry (WARNING while an
                   untrusted plugin file exists that could provide it)
  PX012  WARNING — bare word silently becomes a string but looks like a
                   typo of a defined variable
  PX013  WARNING — SET value is a bare image property (width, contour_count,
                   ...) or command name; it is stored as a string
  PX014  WARNING — the same MEASURE name twice in one block
  PX015  WARNING — CHECK condition has no variable or image value, so it
                   gives the same result on every run
  PX016  WARNING — a result that reads NaN (or 0, or empty) when nothing was
                   found is used without testing the variable that says
                   whether it was
  PX017  ERROR   — a name=value argument names no parameter, repeats a positional
                   one, or a required parameter is missing; wrong number of
                   positional arguments
  PX018  WARNING — a bare word in a text parameter is also a variable name
  PX019  WARNING — a statement after BREAK / CONTINUE / RETURN that no path reaches
  PX020  WARNING — a WHILE whose condition nothing in its body can change
  PX021  ERROR   — a command that cuts an axis-aligned region (CROP, ROI, ...)
                   inside a FRAME that is rotated by a constant angle
  PX022  WARNING — a FUNC reads a global that is only SET after its call (straight-line calls)
  LNKxxx         — linker diagnostics (when the pipeline path is known)

Blocks (IF/ELIF/ELSE, REPEAT, WHILE, FOR, ROI, FRAME, WITH) and INCLUDEd files are
analysed; FUNC bodies are checked for variables and unknown commands.
"""
from __future__ import annotations

import copy
import difflib
import enum
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Set

from pixlang.commands.binding import ArgumentError, ParamSlot, bind_arguments
from pixlang.commands.frames import Frame
from pixlang.commands.functions import BUILTIN_FUNCTIONS
from pixlang.display import escape_controls
from pixlang.linker import IncludeBudget
from pixlang.parser.ast_nodes import (
    AllocStmt,
    Attr,
    BareIdent,
    Binary,
    BreakStmt,
    BufStmt,
    Call,
    Chain,
    CheckStmt,
    Command,
    ContinueStmt,
    Expr,
    ForBlock,
    FrameBlock,
    FuncDef,
    GlobalStmt,
    IfBlock,
    ImportStmt,
    IncludeStmt,
    Index,
    Literal,
    MeasureStmt,
    Pipeline,
    RepeatBlock,
    ReturnStmt,
    RoiBlock,
    SetVar,
    Unary,
    UseStmt,
    VarRef,
    WhileBlock,
    WithBlock,
    expr_source,
    iter_child_bodies,
    statement_exprs,
    walk_expr,
    walk_statements,
)
from pixlang.parser.errors import read_source


class Severity(enum.Enum):
    INFO    = "info"
    WARNING = "warning"
    ERROR   = "error"


@dataclass
class Diagnostic:
    code:     str       # e.g. "PX001"
    severity: Severity
    message:  str
    line:     int = 0
    col:      int = 0
    file:     Optional[str] = None

    def __str__(self):
        icon = {"info": "ℹ", "warning": "⚠", "error": "✗"}[self.severity.value]
        loc  = f"line {self.line}  " if self.line else ""
        if self.file and self.line:
            loc = f"{Path(self.file).name}:{self.line}  "
        return escape_controls(f"  {icon}  [{self.code}] {loc}{self.message}")   # for a terminal; .message stays raw


def _diag(code: str, sev: Severity, msg: str, node: Any = None) -> Diagnostic:
    if node is None:
        return Diagnostic(code, sev, msg)
    return Diagnostic(code, sev, msg, line=node.line, col=getattr(node, "col", 0),
                      file=getattr(node, "file", None))


_RULES: List[Callable] = []

def _rule(fn: Callable) -> Callable:
    _RULES.append(fn)
    return fn


class _Ctx:
    """Pre-computed facts shared by the rules."""

    def __init__(self, pipeline: Pipeline, registry, config_vars: Iterable[str],
                 path: Optional[Path], _stack: tuple = ()):
        self.pipeline = pipeline
        self.registry = registry
        self.path = path
        self.config_vars: Set[str] = set(config_vars)
        self.unresolved_include = False
        self.untrusted_plugins: List[Path] = []
        self._effects: Dict[str, tuple] = {}
        self._includes = IncludeBudget()
        self.main = self._expand(pipeline.commands, path, [])
        self.funcs = {s.name: s for s in self.main if isinstance(s, FuncDef)}
        self.imported: Set[str] = set()
        self.aliases: Set[str] = set()
        for s in self.main:
            if isinstance(s, ImportStmt):
                if s.names:
                    self.imported.update(s.names)
                else:
                    self.aliases.add(s.alias or Path(s.path).stem)
        self.main_body = [s for s in self.main if not isinstance(s, (FuncDef, ImportStmt))]
        self.foreign: Dict[str, tuple] = {}
        self._load_imports(path, _stack)

    def _load_imports(self, cur: Optional[Path], stack: tuple) -> None:
        """Best effort: the FUNCs of imported files that sit next to this one, for what their calls write."""
        from pixlang.parser import parse
        for stmt in self.main:
            if not isinstance(stmt, ImportStmt):
                continue
            base = Path(stmt.file).parent if stmt.file else (cur.parent if cur else None)
            target = (base / stmt.path).resolve() if base is not None else None
            if target is None or not target.is_file() or str(target) in stack:
                continue
            try:
                module = _Ctx(parse(read_source(target), filename=str(target)),
                              self.registry, (), target, stack + (str(target),))
            except SyntaxError:
                continue
            if stmt.names:
                for name in stmt.names:
                    self.foreign[name] = (module, name)
            else:
                alias = stmt.alias or Path(stmt.path).stem
                for name in module.funcs:
                    self.foreign[f"{alias}.{name}"] = (module, name)

    def _expand(self, stmts: List[Any], cur: Optional[Path], stack: List[str]) -> List[Any]:
        """Resolve INCLUDEs (best effort) so rules see included commands."""
        out: List[Any] = []
        for stmt in stmts:
            if isinstance(stmt, IncludeStmt):
                base = Path(stmt.file).parent if stmt.file else (
                    cur.parent if cur else None)
                target = (base / stmt.path).resolve() if base is not None else None
                if target is None or not target.exists() or str(target) in stack:
                    self.unresolved_include = True
                    out.append(stmt)
                    continue
                try:
                    commands, size = self._includes.statements_of(
                        str(target), read_source(target))
                except SyntaxError:
                    self.unresolved_include = True
                    out.append(stmt)
                    continue
                # the linker reports LNK020; here the include just stays unresolved
                if self._includes.charge(size, stack + [str(target)]) is not None:
                    self.unresolved_include = True
                    out.append(stmt)
                    continue
                out.extend(self._expand(copy.deepcopy(commands), target, stack + [str(target)]))
                continue
            out.append(stmt)
        return out

    def func_effects(self, name: str, registry, seen: tuple = ()) -> tuple:
        """``(sure, some)``: variables a call of FUNC *name* writes on every path / on some path.

        Command results live in the global variables, unlike SET and MEASURE inside a FUNC,
        which are local unless the name was declared with GLOBAL.
        """
        if name in self.foreign and name not in seen:
            module, inner = self.foreign[name]
            return module.func_effects(inner, registry)
        fn = self.funcs.get(name)
        if fn is None or name in seen:
            return frozenset(), frozenset()
        if not seen and name in self._effects:
            return self._effects[name]
        flow = _DefinitionFlow(self, registry, [], only_command_results=True, seen=seen + (name,))
        end = flow.run(fn.body, _Defs())
        joined = _join(flow.returns + ([end] if end is not None else [])) or _Defs()
        result = (frozenset(joined.sure), frozenset(joined.some))
        if not seen:
            self._effects[name] = result
        return result

    def is_user_command(self, name: str) -> bool:
        if name in self.funcs or name in self.imported:
            return True
        return "." in name and name.split(".")[0] in self.aliases


def _walk_main(ctx: _Ctx) -> Iterable[Any]:
    yield from walk_statements(ctx.main_body)


def _flatten(stmts: List[Any]) -> List[Command]:
    """Recursively extract all Command nodes from nested blocks (not FUNCs)."""
    cmds: List[Command] = []
    for stmt in stmts:
        if isinstance(stmt, Command):
            cmds.append(stmt)
        elif isinstance(stmt, FuncDef):
            continue
        else:
            for body in iter_child_bodies(stmt):
                cmds.extend(_flatten(body))
    return cmds


_ABSENT = object()


def _passed(cmd: Command, registry, param: str) -> Any:
    """What the call gives for parameter *param*, by position or by name; ``_ABSENT`` if nothing."""
    if param in cmd.named:
        return cmd.named[param]
    if registry is not None and cmd.name in registry:
        names = [name for name, _, _ in registry.get_info(cmd.name).params]
        if param in names and names.index(param) < len(cmd.args):
            return cmd.args[names.index(param)]
    return _ABSENT


def _first_argument(cmd: Command, registry) -> Any:
    if cmd.args:
        return cmd.args[0]
    if cmd.named and registry is not None and cmd.name in registry:
        params = registry.get_info(cmd.name).params
        return _passed(cmd, registry, params[0][0]) if params else _ABSENT
    return _ABSENT


def _arg_text(arg: Any) -> str:
    """Readable text of a command argument (no repr leaks)."""
    if isinstance(arg, str):
        return arg
    if isinstance(arg, BareIdent):
        return arg.name
    return expr_source(arg)


def _calls_in(stmt: Any, ctx) -> List[Any]:
    """The FUNC calls a single statement makes, as nodes carrying the callee's name."""
    calls = []
    if isinstance(stmt, Command) and stmt.name in ctx.funcs:
        calls.append(stmt)
    for value in statement_exprs(stmt):
        calls.extend(n for n in walk_expr(value) if isinstance(n, Call) and n.func in ctx.funcs)
    return calls


def _call_name(call: Any) -> str:
    return call.name if isinstance(call, Command) else call.func


def _global_reads(ctx, name: str, seen: tuple = ()) -> Dict[str, int]:
    """Variables FUNC *name* (and the FUNCs it calls) read without having a local of that name."""
    fn = ctx.funcs[name]
    local = set(fn.params) | _defs_in(fn.body, ctx.registry) | {"ITER", "ITER1"}
    reads: Dict[str, int] = {}
    for stmt in walk_statements(fn.body):
        for ref in _var_refs(stmt):
            if ref.var_name not in local:
                reads.setdefault(ref.var_name, ref.line)
        for call in _calls_in(stmt, ctx):
            callee = _call_name(call)
            if callee not in seen and callee != name:
                for var, line in _global_reads(ctx, callee, seen + (name,)).items():
                    reads.setdefault(var, line)
    return reads


@_rule
def rule_px022_func_reads_global_set_later(ctx, flat, registry):
    """PX022 — a FUNC reads a global that no statement before its call defines.

    FUNC bodies are checked against every global of the file, so the read passes PX005 and
    fails when the call runs. Only calls between top-level statements are judged: inside a
    block it depends on the path whether the global exists by then.
    """
    if ctx.unresolved_include:
        return []
    diags: List[Diagnostic] = []
    patterns: List[re.Pattern[str]] = []
    for cmd in _flatten(ctx.main_body):
        patterns.extend(_declared_variables(cmd, registry)[1])
    defined = set(ctx.config_vars)
    reported: Set[tuple] = set()
    body = ctx.main_body
    for i, stmt in enumerate(body):
        later = _defs_in(body[i:], registry)        # the call runs before its own statement writes
        straight = not any(True for _ in iter_child_bodies(stmt))
        for call in _calls_in(stmt, ctx) if straight else []:
            fname = _call_name(call)
            for var, line in _global_reads(ctx, fname).items():
                if var in defined or var not in later or (fname, var) in reported \
                        or any(p.fullmatch(var) for p in patterns):
                    continue
                reported.add((fname, var))
                diags.append(_diag(
                    "PX022", Severity.WARNING,
                    f"FUNC {fname} reads ${var} (line {line}), but ${var} is only set after "
                    f"this call, so the call stops with an undefined variable. SET ${var} "
                    "before the call, or pass it as a parameter.", call))
        defined |= _defs_in([stmt], registry)
        for node in walk_statements([stmt]):
            for call in _calls_in(node, ctx):
                defined |= ctx.func_effects(_call_name(call), registry)[1]
    return diags


class Linter:
    """
    Run all registered rules over a Pipeline AST.

    Usage:
        linter = Linter(registry)
        diags  = linter.lint(pipeline)                 # in-memory
        diags  = linter.lint(pipeline, path=pxl_path)  # + INCLUDE / linker / toml
        diags  = linter.lint_file(pxl_path)
    """

    def __init__(self, registry=None, ignore: Optional[Iterable[str]] = None,
                 config_vars: Optional[Iterable[str]] = None,
                 untrusted_plugins: Iterable[Path] = ()):
        self.registry = registry  # optional, used to validate command names
        # plugin files that exist but were not loaded: the commands they would add are unknowable
        self.untrusted_plugins = [Path(p) for p in untrusted_plugins]
        self.ignore = set(ignore) if ignore is not None else None
        self.config_vars = set(config_vars) if config_vars is not None else None

    def lint(self, pipeline: Pipeline, path: Optional[Path] = None) -> List[Diagnostic]:
        path = Path(path) if path else None
        ignore, config_vars, search = self.ignore, self.config_vars, []
        if path is not None and (ignore is None or config_vars is None):
            from pixlang.config import load_config
            cfg = load_config(path.resolve())
            if ignore is None:
                ignore = set(cfg.lint_ignore)
            if config_vars is None:
                config_vars = set(cfg.variables)
            search = cfg.link_search_paths
        ignore = ignore or set()

        ctx = _Ctx(pipeline, self.registry, config_vars or (), path)
        ctx.untrusted_plugins = self.untrusted_plugins
        flat = _flatten(ctx.main_body)
        diags: List[Diagnostic] = []

        for rule_fn in _RULES:
            try:
                results = rule_fn(ctx, flat, self.registry)
                if results:
                    diags.extend(results)
            except Exception as exc:     # report, never hide, a broken rule
                diags.append(Diagnostic(
                    "PX000", Severity.WARNING,
                    f"internal lint error in {rule_fn.__name__}: "
                    f"{type(exc).__name__}: {exc}"))

        if path is not None:
            diags.extend(self._link_diagnostics(pipeline, path, search))

        diags = [d for d in diags if d.code not in ignore]
        return sorted(diags, key=lambda d: (d.line, d.code))

    def lint_file(self, path) -> List[Diagnostic]:
        from pixlang.parser import parse
        path = Path(path)
        pipeline = parse(read_source(path), filename=str(path.resolve()))
        return self.lint(pipeline, path=path)

    def _link_diagnostics(self, pipeline: Pipeline, path: Path, search) -> List[Diagnostic]:

        from pixlang.linker import Linker
        try:
            program = Linker(self.registry, search).link_pipeline(
                copy.deepcopy(pipeline), path=path, splice_includes=True,
                raise_on_error=False)
        except SyntaxError as exc:
            return [Diagnostic("PARSE", Severity.ERROR, str(exc),
                               line=exc.lineno or 0, col=exc.offset or 0,
                               file=exc.filename)]
        out = []
        for d in program.diagnostics:
            if d.code == "LNK011":        # unknown command — PX011 covers it
                continue
            sev = Severity.ERROR if d.severity == "error" else Severity.WARNING
            out.append(Diagnostic(d.code, sev, d.message, d.line, d.col, d.file))
        return out + _imported_call_diagnostics(program)

    @property
    def rule_count(self) -> int:
        return len(_RULES)


_IMAGE_SOURCES = {"LOAD", "LOAD_GLOB"}


@_rule
def rule_px001_starts_with_load(ctx, flat, registry):
    """PX001 — pipeline should start by loading an image."""
    for stmt in _walk_main(ctx):
        if isinstance(stmt, (IncludeStmt,)):
            return []                         # unresolved include may load
        if isinstance(stmt, (UseStmt, AllocStmt)):
            return []                         # image comes from a buffer
        if isinstance(stmt, Command):
            if stmt.name in _IMAGE_SOURCES or ctx.is_user_command(stmt.name):
                return []
            return [_diag(
                "PX001", Severity.ERROR,
                f"Pipeline does not start with LOAD (first command is '{stmt.name}'). "
                "No image will be loaded.", stmt)]
    return []


@_rule
def rule_px002_has_save(ctx, flat, registry):
    """PX002 — pipeline should write its output (SAVE / SAVE_EACH)."""
    names = {c.name for c in flat}
    for fn in ctx.funcs.values():
        names |= {c.name for c in _flatten(fn.body)}
    if names & {"SAVE", "SAVE_EACH"} or ctx.unresolved_include:
        return []
    if any(ctx.is_user_command(n) and n not in ctx.funcs for n in names):
        return []                             # an imported FUNC may save
    return [Diagnostic(
        "PX002", Severity.WARNING,
        "Pipeline has no SAVE command. Output will not be written to disk.",
    )]


@_rule
def rule_px003_contours_draw(ctx, flat, registry):
    """PX003 — FIND_CONTOURS should be followed by a draw command."""
    draw_cmds = {"DRAW_BOUNDING_BOXES", "DRAW_CONTOURS"}
    diags = []
    for i, cmd in enumerate(flat):
        if cmd.name == "FIND_CONTOURS":
            following = {c.name for c in flat[i+1:i+4]}
            if not following.intersection(draw_cmds):
                diags.append(_diag(
                    "PX003", Severity.WARNING,
                    "FIND_CONTOURS is not followed by DRAW_BOUNDING_BOXES or DRAW_CONTOURS. "
                    "Detected contours will be discarded.", cmd))
    return diags


def _template_pattern(name: str) -> re.Pattern[str]:
    parts = re.split(r"\{\w+\}", name)
    return re.compile(r"\w+".join(re.escape(p) for p in parts))


def _literal_name(arg: Any) -> Optional[str]:
    if isinstance(arg, str):
        return arg
    return arg.name if isinstance(arg, BareIdent) else None


def _declared_variables(cmd: Command, registry) -> tuple:
    """``(names, patterns)`` of the variables a registry command declares it writes.

    A name that depends on an argument the pipeline does not spell out
    literally can only be matched by shape, hence the patterns.
    """
    if registry is None or cmd.name not in registry:
        return [], []
    names, _ = registry.get_info(cmd.name).written_names(
        [_literal_name(a) for a in cmd.args],
        {key: _literal_name(value) for key, value in cmd.named.items()})
    exact = [n for n in names if "{" not in n]
    return exact, [_template_pattern(n) for n in names if "{" in n]


def _buffer_names(stmt: Any, registry) -> tuple:
    """``(names, dynamic)`` of the buffers and checkpoints a statement creates.

    ``dynamic`` is true when a name is only known as a pattern (``CHECKPOINT $n``).
    """
    if isinstance(stmt, (BufStmt, AllocStmt)):
        return [stmt.name], False
    if not isinstance(stmt, Command) or registry is None or stmt.name not in registry:
        return [], False
    _, slots = registry.get_info(stmt.name).written_names(
        [_literal_name(a) for a in stmt.args],
        {key: _literal_name(value) for key, value in stmt.named.items()})
    return [n for n in slots if "{" not in n], any("{" in n for n in slots)


def _declared_buffers(stmts: List[Any], registry) -> Set[str]:
    """Buffer slots the commands in *stmts* declare they write."""
    names: Set[str] = set()
    if registry is None:
        return names
    for stmt in walk_statements(stmts):
        if isinstance(stmt, Command) and stmt.name in registry:
            _, slots = registry.get_info(stmt.name).written_names(
                [_literal_name(a) for a in stmt.args],
                {key: _literal_name(value) for key, value in stmt.named.items()})
            names.update(n for n in slots if "{" not in n)
    return names


def _defs_in(stmts: List[Any], registry=None) -> Set[str]:
    """Names any statement in *stmts* (recursively) defines."""
    names: Set[str] = set()
    for s in walk_statements(stmts):
        if isinstance(s, SetVar) and s.target is None and s.var_name:
            names.add(s.var_name)
        elif isinstance(s, MeasureStmt):
            names.add(s.name)
        elif isinstance(s, ForBlock):
            names.add(s.var_name)
        elif isinstance(s, RepeatBlock) and s.var_name:
            names.add(s.var_name)
        elif isinstance(s, Command):
            names.update(_declared_variables(s, registry)[0])
    return names


def _producers(registry) -> dict:
    """Variable name -> name of a command that declares it (for error hints)."""
    if registry is None:
        return {}
    return {n: info.name for info in registry.list_info() for n in info.defines if "{" not in n}


class _Ref:
    """Normalised variable use (VarRef or strict IF bare word)."""
    def __init__(self, name, node):
        self.var_name, self.line = name, node.line
        self.col, self.file = node.col, node.file


def _var_refs(stmt: Any) -> List[Any]:
    out = []
    for v in statement_exprs(stmt):
        for n in walk_expr(v):
            if isinstance(n, VarRef):
                out.append(_Ref(n.var_name, n))
            elif isinstance(n, BareIdent) and n.strict == "if" and n.name != "_":
                out.append(_Ref(n.name, n))
    return out


@dataclass
class _Defs:
    """Variables set on every path so far (``sure``) and on some path (``some``).

    ``guards`` remembers, for a name in ``some``, the IF conditions every one of
    its writes sits under, so a later read under the same conditions is not
    reported.
    """
    sure: Set[str] = field(default_factory=set)
    some: Set[str] = field(default_factory=set)
    guards: Dict[str, frozenset] = field(default_factory=dict)

    def copy(self) -> _Defs:
        return _Defs(set(self.sure), set(self.some), dict(self.guards))

    def write(self, name: str, under: frozenset, certain: bool = True) -> None:
        self.guards[name] = self.guards.get(name, under) & under if name in self.some else under
        if certain:
            self.sure.add(name)
        self.some.add(name)

    def forget(self, names: Iterable[str], keep: _Defs) -> None:
        """Drop loop variables that did not exist before the loop."""
        for name in names:
            if name not in keep.sure:
                self.sure.discard(name)
            if name not in keep.some:
                self.some.discard(name)
                self.guards.pop(name, None)


def _join(states: List[_Defs], ambient: frozenset = frozenset()) -> Optional[_Defs]:
    """The state where several paths meet; ``None`` when none of them gets there.

    *ambient* are the conditions the join itself sits under. A path that did not write a name
    says the write is not certain even under them, so only the conditions introduced inside
    the join stay as guards for that name.
    """
    if not states:
        return None
    some = set().union(*(s.some for s in states))
    guards = {}
    for name in some:
        under = [s.guards.get(name, frozenset()) for s in states if name in s.some]
        guards[name] = frozenset.intersection(*under)
        if len(under) < len(states):
            guards[name] -= ambient
    return _Defs(set.intersection(*(s.sure for s in states)), some, guards)


def _runs_at_least_once(stmt: Any) -> bool:
    if isinstance(stmt, RepeatBlock):
        count = _constant_number(stmt.count)
        return count is not None and count >= 1
    if isinstance(stmt, WhileBlock):
        cond = _constant_number(stmt.cond)
        return cond is not None and cond != 0
    start, stop = _constant_number(stmt.start), _constant_number(stmt.stop)
    step = 1 if stmt.step is None else _constant_number(stmt.step)
    if start is None or stop is None or not step:
        return False
    return start <= stop if step > 0 else start >= stop


_LOOPS = (RepeatBlock, WhileBlock, ForBlock)

# Buffers and checkpoints share the flow state with variables under a key no variable name can have.
_BUFFER = "buffer:"
BUFFER_READERS = ("OVERLAY", "BLEND", "COMPARE")


class _DefinitionFlow:
    """Follows which variables exist along the paths of a body, in program order.

    With ``report`` set it also yields a diagnostic for every read of a variable
    that is not defined (error) or only on some paths (warning).
    """

    def __init__(self, ctx, registry, patterns: List[Any], report=None,
                 reported: Optional[Set[str]] = None,
                 hint=lambda name: "", only_command_results: bool = False,
                 seen: tuple = ()):
        self.ctx, self.registry, self.patterns = ctx, registry, patterns
        self.emit, self.hint = report, hint
        self.only_command_results = only_command_results
        self.seen = seen
        self.reported = set() if reported is None else reported
        self.carried: List[Set[str]] = []
        self.under: List[str] = []
        self.loops: List[dict] = []
        self.returns: List[_Defs] = []
        self.declared_global: Set[str] = set()
        self.checking = report is not None

    def run(self, stmts: List[Any], state: _Defs) -> Optional[_Defs]:
        for stmt in stmts:
            if isinstance(stmt, FuncDef):
                continue
            if self.checking and not isinstance(stmt, _LOOPS):
                self._check_reads(stmt, state)
            self._note_writes(stmt, state)
            if isinstance(stmt, IfBlock):
                state = self._branch(stmt, state)
            elif isinstance(stmt, _LOOPS):
                state = self._loop(stmt, state)
            elif isinstance(stmt, (BreakStmt, ContinueStmt)):
                if self.loops:
                    self.loops[-1]["breaks" if isinstance(stmt, BreakStmt) else "nexts"].append(state)
                return None
            elif isinstance(stmt, ReturnStmt):
                self.returns.append(state)
                return None
            else:
                for body in iter_child_bodies(stmt):
                    state = self.run(body, state)
                    if state is None:
                        break
            if state is None:
                return None
        return state

    def _branch(self, stmt: IfBlock, state: _Defs) -> Optional[_Defs]:
        text = stmt.cond_text or expr_source(stmt.cond)
        arms = [(text, stmt.body)] + [(expr_source(c.cond), c.body) for c in stmt.elifs]
        if stmt.else_body:
            arms.append(("!" + text, stmt.else_body))
        decided = _constant_number(stmt.cond)
        if decided is not None and not stmt.elifs:
            # IF 1 / IF 0 pick a side before the run, so the other side is not a path
            arms = arms[:1] if decided else arms[1:]
        reaching = []
        for label, body in arms:
            self.under.append(label)
            out = self.run(body, state.copy())
            self.under.pop()
            if out is not None:
                reaching.append(out)
        if not stmt.else_body and not decided:
            reaching.append(state)
        return _join(reaching, frozenset(self.under))

    def _carried(self, body: List[Any]) -> Set[str]:
        return _defs_in(body, self.registry)

    def _loop(self, stmt: Any, state: _Defs) -> Optional[_Defs]:
        carried = self._carried(stmt.body)
        if self.checking:
            if isinstance(stmt, WhileBlock):
                self.carried.append(carried)
            self._check_reads(stmt, state)
            if isinstance(stmt, WhileBlock):
                self.carried.pop()
        if isinstance(stmt, ForBlock):
            own = {stmt.var_name}
        elif isinstance(stmt, RepeatBlock):
            own = {"ITER", "ITER1"} | ({stmt.var_name} if stmt.var_name else set())
        else:
            own = set()
        if self.checking:
            self.carried.append(carried)
            self._body_pass(stmt, state, own)
            self.carried.pop()
        checking, self.checking = self.checking, False
        end, frame = self._body_pass(stmt, state, own)
        self.checking = checking
        leaving = frame["breaks"] + frame["nexts"] + ([end] if end is not None else [])
        for out in leaving:
            out.forget(own, state)
        if not _runs_at_least_once(stmt):
            leaving.append(state)
        return _join(leaving, frozenset(self.under))

    def _body_pass(self, stmt: Any, state: _Defs, own: Set[str]):
        start = state.copy()
        for name in own:
            start.write(name, frozenset())
        frame = {"breaks": [], "nexts": []}
        self.loops.append(frame)
        end = self.run(stmt.body, start)
        self.loops.pop()
        return end, frame

    def _note_writes(self, stmt: Any, state: _Defs) -> None:
        under = frozenset(self.under)
        for name in _buffer_names(stmt, self.registry)[0]:
            state.write(_BUFFER + name, under)
        if isinstance(stmt, GlobalStmt):
            self.declared_global.update(stmt.names)
        elif isinstance(stmt, SetVar) and stmt.target is None and stmt.var_name:
            if self._writes_caller(stmt.var_name):
                state.write(stmt.var_name, under)
        elif isinstance(stmt, MeasureStmt):
            if self._writes_caller(stmt.name):
                state.write(stmt.name, under)
        elif isinstance(stmt, Command):
            names, patterns = _declared_variables(stmt, self.registry)
            for name in names:
                state.write(name, under)
            self.patterns.extend(patterns)
            if stmt.name in self.ctx.funcs or stmt.name in self.ctx.foreign:
                self._apply_func(stmt.name, state, under)
        for value in statement_exprs(stmt):
            for node in walk_expr(value):
                if isinstance(node, Call) and (node.func in self.ctx.funcs
                                               or node.func in self.ctx.foreign):
                    self._apply_func(node.func, state, under)

    def _writes_caller(self, name: str) -> bool:
        """Whether a SET / MEASURE of *name* is seen by the caller, when analysing a FUNC for its effects."""
        return not self.only_command_results or name in self.declared_global

    def _apply_func(self, name: str, state: _Defs, under: frozenset) -> None:
        sure, some = self.ctx.func_effects(name, self.registry, self.seen)
        for var in sure:
            state.write(var, under)
        for var in some - sure:
            state.write(var, under, certain=False)

    def _check_reads(self, stmt: Any, state: _Defs) -> None:
        for ref in _var_refs(stmt):
            name = ref.var_name
            if name in self.reported or name in state.sure \
                    or any(p.fullmatch(name) for p in self.patterns):
                continue
            if name in state.some:
                guards = state.guards.get(name, frozenset())
                if guards and guards <= set(self.under):
                    continue
                self.reported.add(name)
                self.emit(_diag(
                    "PX005", Severity.WARNING,
                    f"Variable '${name}' may be undefined here: it is only set on some "
                    "paths (one branch of an IF, or a loop that can run zero times or "
                    "stop early). SET it before the IF or loop, or in every branch.", ref))
            elif not any(name in names for names in self.carried):
                self.reported.add(name)
                self.emit(_diag(
                    "PX005", Severity.ERROR,
                    f"Variable '${name}' is used but never defined with SET{self.hint(name)}.",
                    ref))


class _BufferFlow(_DefinitionFlow):
    """The same path analysis for checkpoints and buffers read by OVERLAY, BLEND and COMPARE."""

    def _carried(self, body: List[Any]) -> Set[str]:
        return {_BUFFER + name for stmt in walk_statements(body)
                for name in _buffer_names(stmt, self.registry)[0]}

    def _check_reads(self, stmt: Any, state: _Defs) -> None:
        if not isinstance(stmt, Command) or stmt.name not in BUFFER_READERS:
            return
        first = _first_argument(stmt, self.registry)
        if first is not _ABSENT and not isinstance(first, (str, BareIdent)):
            return                            # computed name: cannot check
        name = "default" if first is _ABSENT else _arg_text(first)
        key = _BUFFER + name
        if key in state.sure:
            return
        if key in state.some:
            guards = state.guards.get(key, frozenset())
            if (guards and guards <= set(self.under)) or name in self.reported:
                return
            self.reported.add(name)
            self.emit(_diag(
                "PX004", Severity.WARNING,
                f"{stmt.name} uses checkpoint '{name}' which may not exist here: it is only "
                "created on some paths (one branch of an IF, or a loop that can run zero "
                "times or stop early). Create it before the IF or loop, or in every branch.",
                stmt))
        elif self.under and any(key in names for names in self.carried):
            return                            # a guarded read of what an earlier pass created
        else:
            self.emit(_diag(
                "PX004", Severity.ERROR,
                f"{stmt.name} references checkpoint '{name}' which has not been "
                "created yet.", stmt))


@_rule
def rule_px004_overlay_needs_checkpoint(ctx, flat, registry):
    """PX004 — OVERLAY / BLEND / COMPARE need a checkpoint that exists on every path."""
    if ctx.unresolved_include or any(
            _buffer_names(s, registry)[1] for s in walk_statements(ctx.main)):
        return []                             # a name only known at run time may be any of them
    diags: List[Diagnostic] = []
    _BufferFlow(ctx, registry, [], diags.append).run(ctx.main_body, _Defs())
    return diags


@_rule
def rule_px005_undefined_variable(ctx, flat, registry):
    """PX005 — $variable used before it is defined, or defined on only some paths."""
    diags: List[Diagnostic] = []
    all_globals = _defs_in(ctx.main_body, registry) | ctx.config_vars
    producers = _producers(registry)
    patterns: List[re.Pattern[str]] = []
    for cmd in _flatten(ctx.main_body):
        patterns.extend(_declared_variables(cmd, registry)[1])

    def hint(name: str) -> str:
        if name in producers:
            return f" ({producers[name]} writes it: run {producers[name]} first)"
        return " (it is SET later — move the SET up)" if name in all_globals else ""

    reported: Set[str] = set()
    _DefinitionFlow(ctx, registry, [], diags.append, reported, hint).run(
        ctx.main_body, _Defs(set(ctx.config_vars), set(ctx.config_vars)))
    declared = {name for fn in ctx.funcs.values() for stmt in walk_statements(fn.body)
                if isinstance(stmt, GlobalStmt) for name in stmt.names}
    for fn in ctx.funcs.values():
        # what the body sets counts from the statement that sets it, so a read before it is found
        known = set(fn.params) | all_globals | declared
        later = _defs_in(fn.body, registry)

        def body_hint(name: str, later=later) -> str:
            if name in later:
                return " (it is SET later in this FUNC — move the SET up)"
            return hint(name)

        _DefinitionFlow(ctx, registry, list(patterns), diags.append, reported, body_hint).run(
            fn.body, _Defs(set(known), set(known)))
    return diags


@_rule
def rule_px006_duplicate_commands(ctx, flat, registry):
    """PX006 — identical consecutive commands in one block (possible copy-paste error).

    Neighbours across a block boundary (ROI, loops, branches) are not
    consecutive, and commands that only measure into variables are skipped.
    """
    diags = []

    def measures(cmd: Command) -> bool:
        if registry is None or cmd.name not in registry:
            return False
        info = registry.get_info(cmd.name)
        return bool(info.defines or info.buffers)

    def scan(stmts: List[Any]) -> None:
        for a, b in zip(stmts, stmts[1:]):
            if (isinstance(a, Command) and isinstance(b, Command) and a.name == b.name
                    and a.args == b.args and a.named == b.named and not measures(a)
                    and a.name not in ("SAVE", "CHECKPOINT", "PRINT_INFO", "ERODE", "DILATE")):
                diags.append(_diag(
                    "PX006", Severity.INFO,
                    f"'{a.name}' appears twice in a row with the same arguments. "
                    "This may be a copy-paste mistake.", b))
        for stmt in stmts:
            for body in iter_child_bodies(stmt):
                scan(body)

    scan(ctx.main_body)
    for fn in ctx.funcs.values():
        scan(fn.body)
    return diags


@_rule
def rule_px007_resize_after_filter(ctx, flat, registry):
    """PX007 — RESIZE after a destructive filter (unusual ordering)."""
    filter_cmds = {"BLUR", "MEDIAN_BLUR", "CANNY", "THRESHOLD", "THRESHOLD_OTSU",
                   "ADAPTIVE_THRESHOLD", "ERODE", "DILATE"}
    diags = []
    seen_filter = False
    for cmd in flat:
        if cmd.name in filter_cmds:
            seen_filter = True
        elif cmd.name == "LOAD":
            seen_filter = False
        elif cmd.name == "RESIZE" and seen_filter:
            diags.append(_diag(
                "PX007", Severity.WARNING,
                "RESIZE appears after a filtering step. "
                "Consider resizing before processing for better performance and results.",
                cmd))
    return diags


@_rule
def rule_px008_repeat_count(ctx, flat, registry):
    """PX008 — REPEAT literal count: negative / non-integer (error), 0 (warning)."""
    diags = []
    for stmt in walk_statements(ctx.main):
        if not isinstance(stmt, RepeatBlock):
            continue
        c = stmt.count
        if isinstance(c, bool) or isinstance(c, str):
            continue
        if isinstance(c, float):
            diags.append(_diag("PX008", Severity.ERROR,
                               f"REPEAT count must be an integer, got {c}.", stmt))
        elif isinstance(c, int) and c < 0:
            diags.append(_diag("PX008", Severity.ERROR,
                               f"REPEAT count must be ≥ 0, got {c}.", stmt))
        elif isinstance(c, int) and c == 0:
            diags.append(_diag("PX008", Severity.WARNING,
                               "REPEAT 0 — the loop body never runs.", stmt))
    return diags


@_rule
def rule_px009_empty_pipeline(ctx, flat, registry):
    """PX009 — pipeline has no commands at all."""
    if not flat and not ctx.funcs and not ctx.main_body:
        return [Diagnostic("PX009", Severity.INFO, "Pipeline is empty.")]
    return []


GRAY_RESULT_COMMANDS = {"GRAYSCALE", "EXTRACT_CHANNEL", "CANNY", "IN_RANGE", "THRESHOLD",
                        "THRESHOLD_OTSU", "ADAPTIVE_THRESHOLD"}
COLOUR_SPACE_PARAM = "space"


def _makes_gray(cmd: Command, registry) -> bool:
    if cmd.name in GRAY_RESULT_COMMANDS:
        return True
    if cmd.name == "CVT_COLOR":
        space = _passed(cmd, registry, COLOUR_SPACE_PARAM)
        return space is not _ABSENT and _arg_text(space).lower() == "gray"
    return False


@_rule
def rule_px010_threshold_before_gray(ctx, flat, registry):
    """PX010 — a threshold on an image that may still be colour.

    A LOAD may or may not give a gray image, so this can only be a hint, and
    THRESHOLD converts to gray itself. Anything that makes the image gray
    (GRAYSCALE, a threshold, EXTRACT_CHANNEL, CVT_COLOR gray, ...) ends it.
    """
    threshold_cmds = {"THRESHOLD", "THRESHOLD_OTSU", "ADAPTIVE_THRESHOLD"}
    diags = []
    gray = False
    for cmd in flat:
        if cmd.name in threshold_cmds and not gray:
            diags.append(_diag(
                "PX010", Severity.INFO,
                f"{cmd.name} is applied to an image that may still be colour (LOAD keeps "
                "its channels); it converts to gray itself, add GRAYSCALE to choose how.", cmd))
        if _makes_gray(cmd, registry):
            gray = True
        elif cmd.name in ("LOAD", "LOAD_GLOB") or (
                cmd.name == "CVT_COLOR" and not _makes_gray(cmd, registry)):
            gray = False
    return diags


def _unknown_functions(ctx) -> List[Diagnostic]:
    diags = []
    for stmt in walk_statements(ctx.main):
        for value in statement_exprs(stmt):
            for node in walk_expr(value):
                if not isinstance(node, Call) or node.func in BUILTIN_FUNCTIONS \
                        or node.func in ctx.funcs or node.func in ctx.imported \
                        or "." in node.func:          # a module alias needs the linker
                    continue
                close = difflib.get_close_matches(
                    node.func, list(BUILTIN_FUNCTIONS) + list(ctx.funcs), n=3, cutoff=0.6)
                hint = f" Did you mean: {', '.join(close)}?" if close else ""
                diags.append(_diag("PX011", Severity.ERROR,
                                   f"Unknown function '{node.func}'.{hint}", node))
    return diags


@_rule
def rule_px011_unknown_commands(ctx, flat, registry):
    """PX011 — command name is neither a FUNC nor a registered command.

    Also a function called in an expression that is neither a builtin, a FUNC nor an imported
    name. With a path the linker reports that (LNK010); without one nothing else would.
    """
    diags = _unknown_functions(ctx) if ctx.path is None and not ctx.unresolved_include else []
    if registry is None:
        return diags
    cmds = list(flat)
    for fn in ctx.funcs.values():
        cmds.extend(_flatten(fn.body))
    for cmd in cmds:
        if cmd.name not in registry and not ctx.is_user_command(cmd.name):
            if ctx.untrusted_plugins:
                files = ", ".join(p.name for p in ctx.untrusted_plugins)
                diags.append(_diag(
                    "PX011", Severity.WARNING,
                    f"Unknown command '{cmd.name}'; it may come from {files}, which is not "
                    f"trusted or was switched off with --no-plugins, and was not loaded. "
                    f"Run with --trust-plugins or set "
                    f"`[plugins] trust_local = true` in pixlang.toml to check it.", cmd))
                continue
            pool = list(registry.list_commands()) + list(ctx.funcs)
            close = difflib.get_close_matches(cmd.name, pool, n=3, cutoff=0.6)
            hint = f" Did you mean: {', '.join(close)}?" if close else ""
            diags.append(_diag("PX011", Severity.ERROR,
                               f"Unknown command '{cmd.name}'.{hint}", cmd))
    return diags


@_rule
def rule_px012_bare_word_typo(ctx, flat, registry):
    """PX012 — bare word that becomes a string but looks like a variable typo."""
    from pixlang.parser.parser import DTYPE_NAMES
    defined = _defs_in(ctx.main_body, registry) | ctx.config_vars
    for fn in ctx.funcs.values():
        defined |= set(fn.params) | _defs_in(fn.body, registry)
    buffers = {s.name for s in walk_statements(ctx.main) if isinstance(s, (BufStmt, AllocStmt))}
    buffers |= _declared_buffers(ctx.main, registry)
    for fn in ctx.funcs.values():
        buffers |= _declared_buffers(fn.body, registry)
    known = defined | buffers | set(DTYPE_NAMES) | {"_"}
    diags = []
    seen: Set[tuple] = set()
    for stmt in walk_statements(ctx.main):
        for value in statement_exprs(stmt):
            for node in walk_expr(value):
                if not isinstance(node, BareIdent) or node.strict or node.name in known:
                    continue
                close = difflib.get_close_matches(node.name, sorted(defined), n=1, cutoff=0.75)
                key = (node.name, node.line)
                if close and key not in seen:
                    seen.add(key)
                    diags.append(_diag(
                        "PX012", Severity.WARNING,
                        f"'{node.name}' is not a variable and will be used as the string "
                        f"\"{node.name}\" — did you mean ${close[0]}?", node))
    return diags


IMAGE_SUBJECT_WORDS = ("width", "height", "channels", "depth", "min", "max",
                       "contour_count", "detection_count", "ndim")


@_rule
def rule_px013_bare_word_in_set(ctx, flat, registry):
    """PX013 — `SET n contour_count` stores the string, not the property."""
    defined = _defs_in(ctx.main_body, registry)
    for fn in ctx.funcs.values():
        defined |= set(fn.params) | _defs_in(fn.body, registry)
    defined |= ctx.config_vars
    defined |= {s.name for s in walk_statements(ctx.main) if isinstance(s, (BufStmt, AllocStmt))}
    diags = []
    for stmt in walk_statements(ctx.main):
        if not isinstance(stmt, SetVar):
            continue
        for node in walk_expr(stmt.value):
            if not isinstance(node, BareIdent) or node.strict or node.name in defined:
                continue
            if node.name in IMAGE_SUBJECT_WORDS:
                diags.append(_diag(
                    "PX013", Severity.WARNING,
                    f"'{node.name}' in SET is the string \"{node.name}\", not the image "
                    f"property — use _.{node.name} to read it.", node))
            elif registry is not None and node.name in registry:
                diags.append(_diag(
                    "PX013", Severity.WARNING,
                    f"'{node.name}' is a command name; in SET it is the string "
                    f"\"{node.name}\" — quote it if that is intended.", node))
    return diags


@_rule
def rule_px014_duplicate_measure(ctx, flat, registry):
    """PX014 — one MEASURE name recorded twice on the same path.

    Only a name an earlier statement of this block, or of an enclosing one,
    records for certain counts: two sibling branches exclude each other, and a
    name recorded in one branch may not be recorded at all.
    """
    diags: List[Diagnostic] = []

    def scan(stmts: List[Any], before: Dict[str, int]) -> Dict[str, int]:
        seen = dict(before)
        for stmt in stmts:
            if isinstance(stmt, FuncDef):
                continue
            if isinstance(stmt, MeasureStmt):
                if stmt.name in seen:
                    diags.append(_diag(
                        "PX014", Severity.WARNING,
                        f"MEASURE '{stmt.name}' is recorded twice on this path (first at "
                        f"line {seen[stmt.name]}); the reports show both values under "
                        "one name.", stmt))
                seen.setdefault(stmt.name, stmt.line)
            elif isinstance(stmt, (RoiBlock, FrameBlock, WithBlock)):
                seen = scan(stmt.body, seen)
            else:
                for body in iter_child_bodies(stmt):
                    scan(body, seen)
        return seen

    scan(ctx.main_body, {})
    for fn in ctx.funcs.values():
        scan(fn.body, {})
    return diags


_NOT_CONSTANT = (VarRef, BareIdent, Call, Index, Attr)


@_rule
def rule_px015_constant_check(ctx, flat, registry):
    """PX015 — a CHECK that cannot depend on the part."""
    diags = []
    for stmt in walk_statements(ctx.main):
        if isinstance(stmt, CheckStmt) \
                and not any(isinstance(n, _NOT_CONSTANT) for n in walk_expr(stmt.cond)):
            diags.append(_diag(
                "PX015", Severity.WARNING,
                f"CHECK {stmt.cond_text} has no variable or image value in it, so it gives "
                "the same result on every run. Compare a measured value, or use "
                "IF ... VERDICT FAIL \"reason\" ... ENDIF to reject on purpose.", stmt))
    return diags


@dataclass(frozen=True)
class MissingValueGuard:
    """How to tell whether a command's results are real.

    ``variable`` is what a pipeline has to test. With a ``parameter``, only a
    call that passes it the literal 0 needs the guard (the parameter is the
    switch that turns "nothing found" from an error into a NaN result). Without
    one, the command never raises, so the guard is needed as soon as one of its
    other results is used.
    """
    variable: str
    parameter: Optional[str] = None
    reads_as: str = "NaN or a poor score"    # what the other results hold when nothing was found


MISSING_VALUE_GUARDS = {
    "CALIPER": MissingValueGuard("cal_n", parameter="min_edges"),
    "FIND_TEMPLATE": MissingValueGuard("tpl_found"),
    "DETECTIONS_TO_VARS": MissingValueGuard("{prefix}_count", reads_as="NaN or empty"),
}


def _constant_number(arg: Any) -> Optional[float]:
    """The value of a literal number, numeric string or arithmetic on those; else ``None``."""
    if isinstance(arg, Literal):
        arg = arg.value
    if isinstance(arg, str):
        try:
            return float(arg)
        except ValueError:
            return None
    if isinstance(arg, (int, float)) and not isinstance(arg, bool):
        return arg
    if isinstance(arg, Unary) and arg.op == "-":
        inner = _constant_number(arg.operand)
        return None if inner is None else -inner
    if isinstance(arg, Binary) and arg.op in ("+", "-", "*"):
        left, right = _constant_number(arg.left), _constant_number(arg.right)
        if left is None or right is None:
            return None
        return {"+": left + right, "-": left - right, "*": left * right}[arg.op]
    return None


def _constant_truth(node: Any) -> Optional[bool]:
    """Whether a condition made only of literals is true or false; ``None`` when it is not constant."""
    from pixlang import memory

    def value(n: Any) -> Any:
        if isinstance(n, Literal):
            return n.value
        if isinstance(n, Unary) and n.op in ("-", "+", "~", "not"):
            return memory.unary(n.op, value(n.operand)) if n.op != "not" else not memory.truth(value(n.operand))
        if isinstance(n, Binary):
            left = value(n.left)
            if n.op == "and":
                return value(n.right) if memory.truth(left) else left
            if n.op == "or":
                return left if memory.truth(left) else value(n.right)
            return memory.binop(n.op, left, value(n.right))
        if isinstance(n, Chain):
            operands = [value(o) for o in n.operands]
            return all(memory.compare(op, a, b) for op, a, b in zip(n.ops, operands, operands[1:]))
        raise LookupError("not constant")

    try:
        return bool(memory.truth(value(node)))
    except (LookupError, TypeError, ValueError, ZeroDivisionError, OverflowError):
        return None


def _variables_read(stmts: Iterable[Any]) -> Set[str]:
    names: Set[str] = set()
    for stmt in stmts:
        for value in statement_exprs(stmt):
            for node in walk_expr(value):
                if isinstance(node, VarRef):
                    names.add(node.var_name)
                elif isinstance(node, BareIdent):
                    names.add(node.name)
    return names


def _can_be_zero(value: Any, assigned: Dict[str, List[Any]], seen: frozenset = frozenset()) -> bool:
    """Whether *value* can be 0 at run time, as far as the pipeline itself shows.

    A variable that nothing in the pipeline sets (a ``--var``, a toml variable,
    a FUNC parameter) is not guessed at.
    """
    number = _constant_number(value)
    if number is not None:
        return number == 0
    if isinstance(value, VarRef):
        if value.var_name in seen or value.var_name not in assigned:
            return False
        return any(_can_be_zero(v, assigned, seen | {value.var_name})
                   for v in assigned[value.var_name])
    return isinstance(value, Expr)


def _assigned_values(ctx) -> Dict[str, List[Any]]:
    """Every value a SET or MEASURE in the pipeline gives each variable."""
    values: Dict[str, List[Any]] = {}
    bodies = [ctx.main_body] + [fn.body for fn in ctx.funcs.values()]
    for stmt in (s for body in bodies for s in walk_statements(body)):
        if isinstance(stmt, SetVar) and stmt.target is None and stmt.var_name:
            values.setdefault(stmt.var_name, []).append(stmt.value)
        elif isinstance(stmt, MeasureStmt):
            values.setdefault(stmt.name, []).append(stmt.value)
        elif isinstance(stmt, ForBlock):
            values.setdefault(stmt.var_name, []).append(stmt.start)
    return values


@_rule
def rule_px016_unguarded_missing_value(ctx, flat, registry):
    """PX016 — NaN results used without testing whether anything was found."""
    if registry is None:
        return []
    diags: List[Diagnostic] = []

    def scan(stmts: List[Any], elsewhere: Set[str]) -> None:
        ordered = list(walk_statements(stmts))
        for i, stmt in enumerate(ordered):
            guard = MISSING_VALUE_GUARDS.get(stmt.name) if isinstance(stmt, Command) else None
            if guard is None or stmt.name not in registry:
                continue
            info = registry.get_info(stmt.name)
            written, _ = info.written_names([_literal_name(a) for a in stmt.args])
            variable = written[info.defines.index(guard.variable)]
            later = ordered[i + 1:]
            until_next_call = next(
                (j for j, s in enumerate(later) if isinstance(s, Command) and s.name == stmt.name),
                len(later))
            read = _variables_read(later[:until_next_call]) | elsewhere
            if variable in read:
                continue
            if guard.parameter:
                given = _passed(stmt, registry, guard.parameter)
                if given is not _ABSENT and _can_be_zero(given, assigned):
                    shown = "0" if _constant_number(given) is not None \
                        else f"{expr_source(given)} (can be 0)"
                    diags.append(_diag(
                        "PX016", Severity.WARNING,
                        f"{stmt.name} with {guard.parameter} {shown} does not stop when nothing is "
                        f"found, but ${variable} is never read afterwards. Missing "
                        "positions are NaN, so a CHECK on them fails with "
                        f"\"operand is not a number\" instead of measuring; test "
                        f"${variable} first.", stmt))
                continue
            unreliable = sorted((set(written) - {variable}) & read)
            if unreliable:
                names = ", ".join(f"${n}" for n in unreliable)
                diags.append(_diag(
                    "PX016", Severity.WARNING,
                    f"{stmt.name} does not stop when nothing is found, so {names} can be "
                    f"{guard.reads_as}, but ${variable} is never read afterwards. "
                    f"Test ${variable} before using them.", stmt))

    assigned = _assigned_values(ctx)
    func_reads = _variables_read(walk_statements([s for fn in ctx.funcs.values() for s in fn.body]))
    scan(ctx.main_body, func_reads)
    for fn in ctx.funcs.values():
        scan(fn.body, set())
    return diags


_LEAVES = {BreakStmt: "BREAK", ContinueStmt: "CONTINUE", ReturnStmt: "RETURN"}


def _leaving_statement(stmt: Any) -> Optional[str]:
    """The BREAK / CONTINUE / RETURN that every path through *stmt* ends in, if any."""
    if type(stmt) in _LEAVES:
        return _LEAVES[type(stmt)]
    if isinstance(stmt, IfBlock) and stmt.else_body:
        arms = [_leaving_block(body) for body in iter_child_bodies(stmt)]
        return arms[0] if all(arms) else None
    if isinstance(stmt, (RoiBlock, FrameBlock, WithBlock)):
        return _leaving_block(stmt.body)
    return None


def _leaving_block(stmts: List[Any]) -> Optional[str]:
    return next((name for name in map(_leaving_statement, stmts) if name), None)


@_rule
def rule_px019_unreachable_code(ctx, flat, registry):
    """PX019 — a statement after BREAK / CONTINUE / RETURN, which no path reaches."""
    diags: List[Diagnostic] = []

    def scan(stmts: List[Any]) -> None:
        for i, stmt in enumerate(stmts):
            leave = _leaving_statement(stmt)
            if leave:
                rest = [s for s in stmts[i + 1:] if not isinstance(s, FuncDef)]
                if rest:
                    diags.append(_diag(
                        "PX019", Severity.WARNING,
                        f"This statement is never reached: every path before it ends in "
                        f"{leave} (line {stmt.line}). Remove it or move it above.", rest[0]))
                break
        for stmt in stmts:
            for body in iter_child_bodies(stmt):
                scan(body)

    scan(ctx.main_body)
    for fn in ctx.funcs.values():
        scan(fn.body)
    return diags


_PLAIN_CONDITION = (Literal, VarRef, Unary, Binary, Chain)


def _body_could_change(body: List[Any], names: Set[str], ctx, registry) -> bool:
    """Whether anything in *body* could change one of the variables *names*, or leave the loop."""
    for stmt in walk_statements(body):
        if isinstance(stmt, (BreakStmt, ReturnStmt)):
            return True
        if isinstance(stmt, SetVar) and (stmt.target is not None or stmt.var_name in names):
            return True
        if isinstance(stmt, MeasureStmt) and stmt.name in names:
            return True
        if isinstance(stmt, (ForBlock, RepeatBlock)) and stmt.var_name in names:
            return True
        if isinstance(stmt, Command):
            if ctx.is_user_command(stmt.name) or registry is None or stmt.name not in registry:
                return True
            exact, patterns = _declared_variables(stmt, registry)
            if names & set(exact) or patterns:
                return True
        if any(isinstance(node, Call) for value in statement_exprs(stmt)
               for node in walk_expr(value)):
            return True
    return False


@_rule
def rule_px020_endless_while(ctx, flat, registry):
    """PX020 — a WHILE whose condition nothing in its body can change or leave."""
    diags: List[Diagnostic] = []
    for stmt in walk_statements(ctx.main_body):
        if not isinstance(stmt, WhileBlock):
            continue
        nodes = list(walk_expr(stmt.cond))
        if not nodes or not all(isinstance(n, _PLAIN_CONDITION) for n in nodes):
            continue
        names = {n.var_name for n in nodes if isinstance(n, VarRef)}
        constant = _constant_truth(stmt.cond)
        if constant is False or (not names and constant is None):
            continue
        if _body_could_change(stmt.body, names, ctx, registry):
            continue
        what = (f"nothing in its body changes {', '.join(f'${n}' for n in sorted(names))}"
                if names else "its condition is always true")
        diags.append(_diag(
            "PX020", Severity.WARNING,
            f"WHILE {stmt.cond_text} never ends: {what} and there is no BREAK or RETURN. "
            "The run stops at the iteration limit.", stmt))
    return diags


@_rule
def rule_px021_axis_aligned_in_rotated_frame(ctx, flat, registry):
    """PX021 — a command that takes an axis-aligned region inside a FRAME rotated by a constant angle.

    A FUNC of this file runs in the frame it is called from, so its body is searched with the
    caller's angle (a FRAME inside the FUNC adds to it). An angle that is not a constant (``angle=$a``) is not known here and
    the run refuses the command instead.
    """
    if registry is None:
        return []
    diags: List[Diagnostic] = []
    reported: Set[int] = set()
    searched: Set[tuple] = set()

    def refuse(stmt: Any, what: str, name: str, angle: float, via: Optional[tuple]) -> None:
        if id(stmt) in reported:
            return
        reported.add(id(stmt))
        where = f" (it runs there through {via[0]}, called at line {via[1]})" if via else ""
        diags.append(_diag(
            "PX021", Severity.ERROR,
            f"{name} {what}, so it cannot run inside a FRAME rotated by {angle:g} degrees{where}. "
            "Level the picture with ROTATE first, or put it outside the FRAME.", stmt))

    def follow(fn: FuncDef, call: Any, angle: float, via: Optional[tuple], active: tuple) -> None:
        if fn.name in active or (fn.name, angle) in searched:
            return
        searched.add((fn.name, angle))
        scan(fn.body, angle, via or (fn.name, call.line), active + (fn.name,))

    def scan(stmts: List[Any], angle: Optional[float], via: Optional[tuple] = None,
             active: tuple = ()) -> None:
        """*angle*: the rotation the enclosing frames add up to, ``None`` when an angle is not a constant."""
        turned = angle is not None and Frame(angle=angle).rotated
        for stmt in stmts:
            if angle is not None and not isinstance(stmt, FuncDef):
                for value in statement_exprs(stmt):
                    for node in walk_expr(value):
                        if isinstance(node, Call) and node.func in ctx.funcs:
                            follow(ctx.funcs[node.func], node, angle, via, active)
            if isinstance(stmt, FrameBlock):
                inner = _constant_number(stmt.angle)
                scan(stmt.body, None if angle is None or inner is None else angle + inner, via, active)
            elif isinstance(stmt, (RoiBlock, WithBlock)):
                if turned and isinstance(stmt, RoiBlock):
                    refuse(stmt, "cuts an axis-aligned region", "ROI", angle, via)
                scan(stmt.body, 0.0, via, active)         # a crop has coordinates of its own
            elif isinstance(stmt, Command):
                if angle is not None and stmt.name in ctx.funcs:
                    follow(ctx.funcs[stmt.name], stmt, angle, via, active)
                elif turned and not ctx.is_user_command(stmt.name) and stmt.name in registry:
                    info = registry.get_info(stmt.name)
                    if info.rotation is None and info.points and _has_position(info, stmt):
                        refuse(stmt, "takes an axis-aligned region", info.name, angle, via)
            elif not isinstance(stmt, FuncDef):
                for body in iter_child_bodies(stmt):
                    scan(body, angle, via, active)

    scan(ctx.main_body, 0.0)
    return diags


def _has_position(info, cmd: Command) -> bool:
    try:
        bound = bind_arguments(info.name, info.slots, cmd.args, cmd.named, info.usage)
    except ArgumentError:
        return False                        # PX017 reports the call
    return info.has_position(bound)


def _arity_message(name: str, low: int, high: Optional[int], usage: str, given: int,
                   missing: Optional[str] = None) -> Optional[str]:
    if given >= low and (high is None or given <= high):
        return None
    want = f"{low}" if low == high else (f"at least {low}" if high is None else f"{low}-{high}")
    hint = f" (missing '{missing}')" if missing and given < low else ""
    return f"{name} expects {want} argument(s), got {given}{hint}. Usage: {usage}"


def _func_arity(fn: FuncDef, node: Any, given: int) -> Optional[Diagnostic]:
    """A call of a FUNC, as a statement or inside an expression, with too few or too many positional arguments."""
    missing = fn.required[given] if given < len(fn.required) else None
    message = _arity_message(fn.name, len(fn.required), len(fn.params), fn.usage, given, missing)
    return _diag("PX017", Severity.ERROR, message, node) if message else None


def _arity_diagnostic(ctx, registry, cmd: Command) -> Optional[Diagnostic]:
    """A call with the wrong number of positional arguments, which would fail at run time."""
    if cmd.name in ctx.funcs:
        return _func_arity(ctx.funcs[cmd.name], cmd, len(cmd.args))
    if cmd.name in registry:
        info = registry.get_info(cmd.name)
        low, high = info.arity
        message = _arity_message(cmd.name, low, high, info.usage, len(cmd.args))
        return _diag("PX017", Severity.ERROR, message, cmd) if message else None
    return None


def _call_diagnostics(ctx) -> List[Diagnostic]:
    """Arity of the calls of this file's own FUNCs inside expressions (``SET a area()``)."""
    out: List[Diagnostic] = []
    bodies = [ctx.main_body] + [fn.body for fn in ctx.funcs.values()]
    for stmt in (s for body in bodies for s in walk_statements(body)):
        for value in statement_exprs(stmt):
            for node in walk_expr(value):
                if isinstance(node, Call) and node.func in ctx.funcs:
                    diag = _func_arity(ctx.funcs[node.func], node, len(node.args))
                    if diag is not None:
                        out.append(diag)
    return out


def _imported_call_diagnostics(program) -> List[Diagnostic]:
    """Arity and names of calls to FUNCs the linker took from other files (``L.GRID``, ``GRID``, ``L.area(1)``)."""
    entry = program.units.get(program.entry)
    out: List[Diagnostic] = []
    for ref in entry.refs if entry is not None else ():
        qual = ref.node.func_ref
        if qual is None or program.func_units.get(qual) == program.entry:
            continue                                  # a FUNC of this file: the rules above did it
        fn = program.functions[qual]
        node = ref.node
        if ref.kind == "call" and fn.is_command:
            continue                                  # LNK009 says it cannot be called in an expression
        if isinstance(node, Command) and node.named:
            slots = [ParamSlot(name, name not in fn.defaults) for name in fn.params]
            try:
                bind_arguments(fn.name, slots, node.args, node.named, fn.usage)
            except ArgumentError as exc:
                line, col = node.name_locs.get(exc.argument, (node.line, node.col))
                out.append(Diagnostic("PX017", Severity.ERROR, " ".join(str(exc).split()),
                                      line=line, col=col, file=node.file))
            continue
        diag = _func_arity(fn, node, len(node.args))
        if diag is not None:
            out.append(diag)
    return out


@_rule
def rule_px017_named_arguments(ctx, flat, registry):
    """PX017 — a name=value argument that cannot be bound to a parameter."""
    if registry is None:
        return []
    diags: List[Diagnostic] = []
    cmds = list(flat)
    for fn in ctx.funcs.values():
        cmds.extend(_flatten(fn.body))
    diags.extend(_call_diagnostics(ctx))
    for cmd in cmds:
        if not cmd.named:
            diag = _arity_diagnostic(ctx, registry, cmd)
            if diag is not None:
                diags.append(diag)
            continue
        if cmd.name in ctx.funcs:
            fn = ctx.funcs[cmd.name]
            slots = [ParamSlot(name, name not in fn.defaults) for name in fn.params]
            usage = fn.usage
            owner = fn.name
        elif cmd.name in registry:
            info = registry.get_info(cmd.name)
            slots, usage, owner = info.slots, info.usage, info.name
        else:
            continue                          # PX011 reports the command
        try:
            bind_arguments(owner, slots, cmd.args, cmd.named, usage)
        except ArgumentError as exc:
            line, col = cmd.name_locs.get(exc.argument, (cmd.line, cmd.col))
            diags.append(Diagnostic("PX017", Severity.ERROR, " ".join(str(exc).split()),
                                    line=line, col=col, file=cmd.file))
    return diags


@_rule
def rule_px018_bare_word_is_a_variable(ctx, flat, registry):
    """PX018 — a bare word for a text parameter that is also a variable reads the variable."""
    if registry is None:
        return []
    defined = _defs_in(ctx.main_body, registry) | ctx.config_vars
    for fn in ctx.funcs.values():
        defined |= set(fn.params) | _defs_in(fn.body, registry)
    cmds = list(flat)
    for fn in ctx.funcs.values():
        cmds.extend(_flatten(fn.body))
    diags: List[Diagnostic] = []
    for cmd in cmds:
        if cmd.name in ctx.funcs or cmd.name not in registry:
            continue
        info = registry.get_info(cmd.name)
        types = {name.lstrip("*"): kind for name, kind, _ in info.params}
        order = [p.name for p in info.arguments]
        given = list(zip(order, cmd.args)) + list(cmd.named.items())
        for pname, arg in given:
            if not isinstance(arg, BareIdent) or arg.strict or arg.name not in defined:
                continue
            if types.get(pname) != "str" or arg.name.lower() in info.choices.get(pname, ()):
                continue
            diags.append(_diag(
                "PX018", Severity.WARNING,
                f"bare word {arg.name} is also a variable, so {cmd.name} reads its value; "
                f"write ${arg.name} for the variable or \"{arg.name}\" for the text.", arg))
    return diags
