"""
PixLang Execution Engine

Runs a LinkedProgram (see pixlang.linker) — or a bare Pipeline, which is
linked on the fly (INCLUDE then stays a run-time statement resolved relative
to the including file, as before).

State
  self.image                 the current-image register ``_``
  context["vars"]            GLOBAL variables (commands may read/write them)
  context["checkpoints"]     named buffer slots (CHECKPOINT, BUF, ALLOC);
                             also reachable as context["buffers"]
  context["buffer_gen"]      slot generation counters (pointer validation)

Scoping
  Each FUNC call gets its own frame: SET writes locals unless the name was
  declared GLOBAL; reads fall back to globals. Loop variables ($ITER, $ITER1,
  FOR / REPEAT ... AS names) live in a per-loop scope and disappear when the
  loop ends; $ITER / $ITER1 always describe the innermost REPEAT.

Errors
  PixRuntimeError (RuntimeError) with .line .col .file and a PixLang call
  stack; failed ASSERTs raise PixAssertionError (AssertionError).

Results
  MEASURE and CHECK append to context["results"] and never stop the run; a
  failed ASSERT is recorded as a failed check before it stops it. ``results``
  and ``verdict`` expose them.
"""
from __future__ import annotations

import math
import re
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

from pixlang import memory
from pixlang.commands.binding import ArgumentError, ParamSlot, bind_arguments
from pixlang.commands.confine import PathConfinementError, PathGuard
from pixlang.commands.errors import CommandError
from pixlang.commands.frames import FOLLOWS_AS_FRAME, FOLLOWS_AS_POINTS, FRAME_KEY, whole_pixels
from pixlang.commands.functions import BUILTIN_FUNCTIONS
from pixlang.commands.image import unwrap, wrap
from pixlang.commands.limits import (
    DEFAULT_LIMITS,
    ArrayLimits,
    check_array,
    check_live,
    check_result,
    enforce,
    owner_of,
)
from pixlang.commands.registry import (
    GEOMETRIC_META_KEYS,
    CommandRegistry,
    UnknownCommandError,
    translate_geometry,
)
from pixlang.commands.templates import TemplateError
from pixlang.display import clip, escape_controls, short_repr
from pixlang.executor.interpolation import interpolate
from pixlang.memory import Ref
from pixlang.parser.ast_nodes import (
    AllocStmt,
    AssertStmt,
    AsType,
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
    FreeStmt,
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
    Slice,
    Statement,
    Unary,
    UseStmt,
    VarRef,
    VerdictStmt,
    WhileBlock,
    WithBlock,
    expr_source,
)
from pixlang.parser.errors import (
    PixAssertionError,
    PixRuntimeError,
    PixSyntaxError,
    SourceLoc,
    format_loc,
    read_source,
)

from .frames import OriginStack
from .profile import MIB, Profiler, peak_rss_bytes, size_text
from .results import Check, Measurement, Result, RunReport, Verdict, verdict_of

if TYPE_CHECKING:
    from pixlang.linker import LinkedProgram
    from pixlang.plugins.loader import PluginLoader


# Statements whose bare words may name an image property (``width``, ...)
# Relative slack when FOR decides whether the stop value is reached, so
# FOR i = 0 TO 0.3 STEP 0.1 includes 0.3 although 0.3 / 0.1 is 2.9999999999999996.
FOR_STOP_TOLERANCE = 1e-9

# Longest value shown in a ROI region error; a 300-digit coordinate is no help.
ROI_VALUE_DISPLAY = 20

SUBJECT_STATEMENTS = ("assert", "check", "measure")

# Variables that other tools define, named in the "undefined variable" message
SCALE_VARIABLE = "mm_per_px"
DEFAULT_INPUT_VARIABLE = "input"

# Legacy ASSERT subjects measured on the current image
IMAGE_SUBJECTS = ("width", "height", "channels", "depth", "min", "max",
                  "contour_count", "detection_count", "ndim")

# Properties of the current image that are not plain array attributes; reachable
# as `_.min`, `_.contour_count` ... in any expression
IMAGE_ONLY_SUBJECTS = ("min", "max", "contour_count", "detection_count")

# Kept for importers of the old location
_OPS = {op: (lambda o: (lambda a, b: memory.compare(o, a, b)))(op)
        for op in ("==", "!=", "<", ">", "<=", ">=")}


class _Signal(Exception):
    """Base for non-error control transfer."""


class _BreakSignal(_Signal):
    pass


class _ContinueSignal(_Signal):
    pass


class _ReturnSignal(_Signal):
    def __init__(self, value: Any):
        super().__init__()
        self.value = value


class _Frame:
    """One activation record."""

    def __init__(self, name: str, unit: Optional[str], top: bool,
                 call_node: Any = None, func: Optional[FuncDef] = None):
        self.name = name
        self.unit = unit
        self.top = top
        self.call_node = call_node
        self.func = func
        self.locals: Dict[str, Any] = {}
        self.globals_declared: set = set()
        self.scopes: List[Dict[str, Any]] = []   # loop-variable scopes


class Executor:
    MAX_CALL_DEPTH = 256
    DEFAULT_MAX_LOOP_ITERATIONS = 1_000_000

    def __init__(
        self,
        registry: CommandRegistry,
        verbose: bool = False,
        plugin_loader: Optional[PluginLoader] = None,
        pipeline_path: Optional[Path] = None,
        max_loop_iterations: Optional[int] = None,
        path_guard: Optional[PathGuard] = None,
        array_limits: ArrayLimits = DEFAULT_LIMITS,
        profiler: Optional[Profiler] = None,
    ):
        self.registry      = registry
        self.profiler      = profiler
        self.verbose       = verbose
        self.plugin_loader = plugin_loader
        self.pipeline_path = Path(pipeline_path) if pipeline_path else None
        self.max_loop_iterations = max_loop_iterations
        self.path_guard = path_guard
        self.array_limits = array_limits

        # Shared mutable state threaded through the entire pipeline
        self.context: Dict[str, Any] = {
            "checkpoints": {},   # CHECKPOINT / OVERLAY / BUF / ALLOC
            "vars":        {},   # global variables
            "stats":       {     # used by PIPELINE_STATS
                "commands_executed": 0,
                "total_ms":          0.0,
                "command_times":     {},
            },
            "buffer_gen":  {},   # slot -> generation counter
            "buffer_freed": {},  # slot -> line where it was FREEd
            "results":     [],   # MEASURE / CHECK records, in execution order
            "checks_evaluated": 0,   # CHECK and ASSERT statements reached, passed or not
        }
        self.context["buffers"] = self.context["checkpoints"]
        if path_guard is not None:
            self.context["path_guard"] = path_guard   # for commands that build paths at run time

        self.image: Any = None
        self.program: Optional[LinkedProgram] = None
        self._linker = None
        self._frames: List[_Frame] = []
        self._pending: List[np.ndarray] = []     # operands of an expression that is still being evaluated
        self.origins = OriginStack()
        self._include_stack: List[str] = []
        self._current: Any = None          # statement being executed
        self._nan_reads: Optional[List[str]] = None   # NaN variables read by the condition being judged
        self.error: Optional[BaseException] = None   # why the last run did not finish
        self.duration_ms = 0.0

    def _load_plugins(self) -> None:
        if self.plugin_loader is None:
            return
        loader = self.plugin_loader
        loader.load_entrypoints()
        if self.pipeline_path:
            loader.load_local(self.pipeline_path)
        loader.load_directory()
        if self.verbose and loader.manifests:
            print("  Plugins:")
            print(loader.summary())
            print()

    def run(self, pipeline: Union[Pipeline, LinkedProgram]) -> Any:
        """Execute a Pipeline or LinkedProgram; returns the final image."""
        self._load_plugins()
        total_start = time.perf_counter()

        self.error = None
        try:
            with self._deep_recursion(), enforce(self.array_limits, self.live_buffers):
                self._prepare(pipeline)
                self.image = None
                self._run_program()
        except PixAssertionError:
            raise                      # already recorded as a failed check
        except BaseException as exc:   # re-raised: only notes why the run did not finish
            self.error = exc
            raise
        finally:
            self.duration_ms = (time.perf_counter() - total_start) * 1000

        total_ms = self.duration_ms
        self.context["stats"]["total_ms"] = total_ms
        if self.verbose:
            print(f"\n  Pipeline finished in {total_ms:.1f} ms  "
                  f"({self.context['stats']['commands_executed']} commands)")
        return self.image

    @property
    def results(self) -> Tuple[Result, ...]:
        """Snapshot of the measurements and checks recorded so far."""
        return tuple(self.context["results"])

    @property
    def verdict(self) -> Verdict:
        return verdict_of(self.context["results"], self.error)

    def report(self, input_path: Optional[str] = None,
               error: Optional[BaseException] = None) -> RunReport:
        """The run as a report; pass *error* for a failure the executor did not see."""
        error = error if error is not None else self.error
        entry = self._entry_file()
        return RunReport(
            pipeline=entry or "<memory>", input=input_path,
            verdict=verdict_of(self.context["results"], error),
            duration_ms=self.duration_ms, results=self.results,
            error=None if error is None else str(error),
            checks_evaluated=self.context["checks_evaluated"],
            profile=None if self.profiler is None else self.profiler.snapshot())

    def _record(self, result: Result) -> None:
        self.context["results"].append(result)

    def _prepare(self, pipeline: Any) -> None:
        """Link a bare Pipeline (lazily, INCLUDE stays a runtime statement)."""
        from pixlang.linker import LinkedProgram
        cfg = None
        if self.pipeline_path is not None:
            from pixlang.config import load_config
            cfg = load_config(self.pipeline_path.resolve())
        if self.max_loop_iterations is None:
            self.max_loop_iterations = (cfg.max_loop_iterations if cfg
                                        else self.DEFAULT_MAX_LOOP_ITERATIONS)
        linker = self._get_linker(cfg)
        if isinstance(pipeline, LinkedProgram):
            self.program = pipeline
        else:
            self.program = linker.link_pipeline(
                pipeline, path=self.pipeline_path, splice_includes=False)
        self._frames = [_Frame("<main>", self.program.entry, top=True)]

    def _get_linker(self, cfg=None):
        if self._linker is None:
            from pixlang.linker import Linker
            paths = cfg.link_search_paths if cfg else []
            self._linker = Linker(self.registry, paths, guard=self.path_guard, ctx=self.context)
        return self._linker

    def _check_defaults(self) -> None:
        """Evaluate every FUNC default once, so a bad one fails at its FUNC line, call or no call."""
        for fn in self.program.functions.values():
            for name, default in fn.defaults.items():
                try:
                    self._eval(default)
                except PixRuntimeError as exc:
                    # the evaluator adds "(in '<expression>')", which the FUNC line already shows
                    reason = re.sub(r" \(in '.*'\)$", "", exc.msg)
                    raise self._error(f"default for parameter {name} of {fn.name}: {reason}",
                                      default) from None

    def _run_program(self) -> None:
        prog = self.program
        self._check_defaults()
        for unit, stmts in prog.init:
            if unit == prog.entry or not stmts:
                continue
            self._frames.append(_Frame(f"<init {Path(unit).name}>", unit, top=True))
            try:
                self._exec_block(stmts)
            finally:
                self._frames.pop()
        self._exec_block(prog.body)

    @contextmanager
    def _deep_recursion(self):
        old = sys.getrecursionlimit()
        if old < 20000:
            sys.setrecursionlimit(20000)
        try:
            yield
        finally:
            sys.setrecursionlimit(old)

    def _run_body(self, stmts: List[Statement], image: Any) -> Any:
        """Run *stmts* with *image* as ``_`` and return the resulting image.

        Kept for callers that run a statement list directly (e.g. the editor's capturing executor). If no
        program has been prepared yet, the statements are linked first.
        """
        if self.program is None:
            with self._deep_recursion():
                self._prepare(Pipeline(commands=list(stmts)))
                self.image = image
                self._run_program()
            return self.image
        if not self._frames:
            self._frames = [_Frame("<main>", self.program.entry, top=True)]
        self.image = image
        self._exec_block(stmts)
        return self.image

    # single-statement entry points: (stmt, image) -> image
    def _exec_set(self, stmt, image=None):     return self._run_body([stmt], image)
    def _exec_if(self, stmt, image=None):      return self._run_body([stmt], image)
    def _exec_repeat(self, stmt, image=None):  return self._run_body([stmt], image)
    def _exec_command(self, stmt, image=None): return self._run_body([stmt], image)
    def _exec_include(self, stmt, image=None): return self._run_body([stmt], image)
    def _exec_assert(self, stmt, image=None):  return self._run_body([stmt], image)
    def _exec_roi(self, stmt, image=None):     return self._run_body([stmt], image)

    def _exec_block(self, stmts: List[Any]) -> None:
        for stmt in stmts:
            self._current = stmt
            self.on_statement(stmt)
            handler = self._HANDLERS.get(type(stmt))
            if handler is None:
                raise self._error(f"cannot execute {type(stmt).__name__}", stmt)
            try:
                handler(self, stmt)
            except (_Signal, PixRuntimeError, PixAssertionError, PixSyntaxError):
                raise
            except RecursionError:
                raise self._error("expression or call nesting too deep", stmt) from None
            except Exception as exc:
                raise self._error(str(exc), stmt) from exc

    # Editors, debuggers and test harnesses subclass Executor and override the
    # hooks on_statement, before_command, after_command and check_include_path; they read the run state through the two properties.

    @property
    def call_depth(self) -> int:
        """Number of active pipeline frames (1 in the main program)."""
        return len(self._frames)

    @property
    def frames(self) -> Tuple[Any, ...]:
        """Snapshot of the call stack, outermost first; each frame has ``name`` and ``locals``."""
        return tuple(self._frames)


    def on_statement(self, stmt: Any) -> None:
        """Called before every statement executes (tracing, cancellation)."""

    def before_command(self, cmd: Command) -> Command:
        """Called before a registry command runs; may return a rewritten Command."""
        return cmd

    def after_command(self, cmd: Command, elapsed_ms: float) -> None:
        """Called after a registry command succeeded."""

    def _trace(self, node: Any = None) -> List[str]:
        """PixLang call stack, outermost first."""
        if len(self._frames) <= 1:
            return []
        out = []
        for i, frame in enumerate(self._frames[1:], start=1):
            call = frame.call_node
            where = format_loc(call.file or self._entry_file(), call.line, call.col) if call else "?"
            caller = self._frames[i - 1].name
            out.append(f"{where}: in {caller}: call {frame.name}")
        if node is not None:
            out.append(f"{format_loc(node.file or self._entry_file(), node.line, node.col)}: "
                       f"in {self._frames[-1].name}")
        return out

    def _entry_file(self) -> Optional[str]:
        return str(self.pipeline_path) if self.pipeline_path else None

    def _error(self, msg: str, node: Any = None, raw: bool = False) -> PixRuntimeError:
        node = node if node is not None else self._current
        line = getattr(node, "line", 0) or 0
        col = getattr(node, "col", 0) or 0
        file = getattr(node, "file", None)
        return PixRuntimeError(msg, line=line, col=col, file=file,
                               trace=self._trace(node), raw=raw)

    @property
    def _frame(self) -> _Frame:
        if not self._frames:
            self._frames = [_Frame("<main>", self.program.entry if self.program else None,
                                   top=True)]
        return self._frames[-1]

    def _lookup(self, name: str):
        """Return (found, value) following scope → locals → globals."""
        frame = self._frame
        for scope in reversed(frame.scopes):
            if name in scope:
                return True, scope[name]
        if not frame.top and name in frame.locals and name not in frame.globals_declared:
            return True, frame.locals[name]
        g = self.context["vars"]
        if name in g:
            return True, g[name]
        return False, None

    def _assign(self, name: str, value: Any) -> None:
        frame = self._frame
        for scope in reversed(frame.scopes):
            if name in scope:
                scope[name] = value
                if name in ("ITER", "ITER1"):
                    self.context["vars"][name] = value
                return
        if frame.top or name in frame.globals_declared:
            self.context["vars"][name] = value
        else:
            frame.locals[name] = value

    def _visible_names(self) -> List[str]:
        frame = self._frame
        names = set(self.context["vars"])
        if not frame.top:
            names |= set(frame.locals)
        for s in frame.scopes:
            names |= set(s)
        return sorted(names)

    @contextmanager
    def _loop_scope(self, mirror_iter: bool = False):
        """Push a loop-variable scope; restore $ITER/$ITER1 mirrors afterwards."""
        scope: Dict[str, Any] = {}
        g = self.context["vars"]
        saved = {k: g[k] for k in ("ITER", "ITER1") if k in g} if mirror_iter else None
        self._frame.scopes.append(scope)
        try:
            yield scope
        finally:
            self._frame.scopes.pop()
            if mirror_iter:
                for k in ("ITER", "ITER1"):
                    if k in saved:
                        g[k] = saved[k]
                    else:
                        g.pop(k, None)

    def _do_set(self, stmt: SetVar) -> None:
        value = self._eval(stmt.value)
        if stmt.target is not None:
            self._store(stmt.target, value, stmt)
            if self.verbose:
                print(f"  {'≡':2} SET {expr_source(stmt.target):<22} = {short_repr(value)}")
            return
        if stmt.var_name == "_":
            self.image = self._as_image(value, stmt)
            return
        if isinstance(value, Ref):
            self._check_ref(value, stmt)
        self._assign(stmt.var_name, value)
        if self.verbose:
            print(f"  {'≡':2} SET {stmt.var_name:<22} = {short_repr(value)}")

    def _store(self, target: Any, value: Any, stmt: Any) -> None:
        """POKE: write through an index target or a dereferenced pointer."""
        if isinstance(target, Unary) and target.op == "*":
            ref = self._eval(target.operand)
            if not isinstance(ref, Ref):
                raise self._error(f"cannot dereference {memory.type_name(ref)} "
                                  f"'{expr_source(target.operand)}' (not a pointer)", target)
            view = self._deref(ref, target)
            view[...] = memory.store_cast(view, self._plain(value))
            return
        if isinstance(target, Index):
            container = self._eval_container(target.target)
            idx = self._eval_indices(target.indices)
            try:
                container[idx] = memory.store_cast(container, self._plain(value))
            except IndexError as exc:
                raise self._error(f"index out of bounds: {expr_source(target)} "
                                  f"for buffer of shape {container.shape} ({exc})", target)
            return
        raise self._error("invalid assignment target", stmt)

    def _eval_container(self, node: Any) -> np.ndarray:
        """Evaluate the array an index assignment writes into (by reference)."""
        value = self._eval(node)
        if isinstance(value, Ref):
            value = self._deref(value, node)
        if not isinstance(value, np.ndarray):
            raise self._error(f"'{expr_source(node)}' is not a buffer "
                              f"(got {memory.type_name(value)})", node)
        return value

    def _do_if(self, stmt: IfBlock) -> None:
        cond = stmt.cond
        if cond is None:          # programmatically built node without a parsed condition
            cond = Binary(op=stmt.op, left=BareIdent(name=stmt.var_name, strict="if",
                                                     line=stmt.line, file=stmt.file),
                          right=stmt.cmp_value, line=stmt.line, col=stmt.col, file=stmt.file)
        branches = [(cond, stmt.body)] + [(c.cond, c.body) for c in stmt.elifs]
        for c, body in branches:
            ok = self._holds(c)
            if self.verbose:
                tick = "✓" if ok else "✗"
                print(f"  {tick}  IF {escape_controls(_cond_text(c))}  → "
                      f"{'True — executing body' if ok else 'False'}")
            if ok:
                self._exec_block(body)
                return
        if stmt.else_body:
            self._exec_block(stmt.else_body)

    def _int_count(self, value: Any, what: str, node: Any) -> int:
        if isinstance(value, str):
            try:
                value = int(value, 0)
            except ValueError:
                pass
        if isinstance(value, (np.integer,)):
            value = int(value)
        if isinstance(value, bool) or not isinstance(value, int):
            raise self._error(f"[{what}] Count must be an integer, got "
                              f"{memory.type_name(value)} {value!r}", node)
        return value

    def _do_repeat(self, stmt: RepeatBlock) -> None:
        count = self._int_count(self._eval(stmt.count), "REPEAT", stmt)
        if count < 0:
            raise self._error(f"[REPEAT] Count must be ≥ 0, got {count}", stmt)
        if self.verbose:
            print(f"  ↻  REPEAT {count}")
        g = self.context["vars"]
        with self._loop_scope(mirror_iter=True) as scope:
            for i in range(count):
                scope["ITER"] = g["ITER"] = i          # $ITER  (0-based)
                scope["ITER1"] = g["ITER1"] = i + 1    # $ITER1 (1-based)
                if stmt.var_name:
                    scope[stmt.var_name] = i
                try:
                    self._exec_block(stmt.body)
                except _BreakSignal:
                    break
                except _ContinueSignal:
                    continue

    def _do_while(self, stmt: WhileBlock) -> None:
        cap = self.max_loop_iterations or self.DEFAULT_MAX_LOOP_ITERATIONS
        n = 0
        with self._loop_scope():
            while self._holds(stmt.cond):
                n += 1
                if n > cap:
                    raise self._error(
                        f"[WHILE] loop exceeded {cap} iterations — infinite loop? "
                        f"(raise [run] max_loop_iterations in pixlang.toml)", stmt)
                try:
                    self._exec_block(stmt.body)
                except _BreakSignal:
                    break
                except _ContinueSignal:
                    continue

    def _do_for(self, stmt: ForBlock) -> None:
        start = self._number(self._eval(stmt.start), "FOR start", stmt)
        stop = self._number(self._eval(stmt.stop), "FOR end", stmt)
        step = 1 if stmt.step is None else self._number(self._eval(stmt.step), "FOR STEP", stmt)
        if step == 0:
            raise self._error("[FOR] STEP must not be 0", stmt)
        cap = self.max_loop_iterations or self.DEFAULT_MAX_LOOP_ITERATIONS
        count = self._for_count(start, stop, step, stmt)
        if count > cap:
            raise self._error(f"[FOR] loop exceeded {cap} iterations", stmt)
        with self._loop_scope() as scope:
            for k in range(count):
                # start + k*step, not a running sum, so rounding errors do not pile up
                value = start if k == 0 else start + k * step
                if (value > stop) if step > 0 else (value < stop):
                    value = stop    # the tolerance admitted it, so it is the stop value
                scope[stmt.var_name] = value
                try:
                    self._exec_block(stmt.body)
                except _BreakSignal:
                    break
                except _ContinueSignal:
                    pass

    def _for_count(self, start, stop, step, node) -> int:
        """How many values FOR visits; stop is inclusive up to a rounding tolerance."""
        if start + step == start:
            raise self._error(f"[FOR] STEP is too small to change {start!r}", node)
        if isinstance(start, int) and isinstance(stop, int) and isinstance(step, int):
            return max(0, (stop - start) // step + 1)
        span = (stop - start) / step
        if span != span or span < 0:        # NaN bounds and empty ranges run zero times
            return 0
        if span == math.inf:
            return sys.maxsize
        return int(span + FOR_STOP_TOLERANCE * max(1.0, span)) + 1

    def _number(self, v: Any, what: str, node: Any):
        v = memory.to_python(v)
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise self._error(f"[{what}] must be a number, got {memory.type_name(v)} {v!r}", node)
        return v

    def _do_break(self, stmt: BreakStmt) -> None:
        raise _BreakSignal()

    def _do_continue(self, stmt: ContinueStmt) -> None:
        raise _ContinueSignal()

    def _do_command(self, cmd: Command) -> None:
        qual = self.program.lookup(self._frame.unit, cmd.name) if self.program else None
        if qual is not None:
            fn = self.program.functions[qual]
            args = [self._resolve(a) for a in cmd.args]
            if cmd.named:
                slots = [ParamSlot(name, name not in fn.defaults,
                                   self._eval(fn.defaults[name]) if name in fn.defaults else None)
                         for name in fn.params]
                args = self._bind_named(
                    cmd, lambda named: bind_arguments(fn.name, slots, args, named, fn.usage))
            self._call_function(fn, qual, args, cmd)
            return
        if "." in cmd.name:
            raise self._error(f"Unknown command '{cmd.name}' (no such module function)", cmd)

        cmd = self.before_command(cmd)
        info = self.registry.get_info(cmd.name) if cmd.name.upper() in self.registry else None
        positional = ([p.name for p in info.arguments if p.kind is not p.VAR_POSITIONAL]
                      if info is not None else [])
        resolved_args = [self._resolve(a, self._words_at(info, positional, i))
                         for i, a in enumerate(cmd.args)]
        if self.profiler is not None:
            self.profiler.begin()
        t0 = time.perf_counter()
        try:
            if cmd.named:
                resolved_args = self._bind_named(
                    cmd, lambda named: self.registry.bind(cmd.name, resolved_args, named), info)
            resolved_args = self._confine_args(cmd.name, resolved_args)
            resolved_args = self._shift_positions(cmd.name, resolved_args)
            self.image = self.registry.invoke(cmd.name, self.image, resolved_args, self.context)
        except PixRuntimeError:
            raise
        except UnknownCommandError as exc:
            if cmd.name.upper() not in self.registry:
                raise self._error(exc.message, cmd) from exc
            raise self._command_error(cmd, resolved_args, exc) from exc
        except Exception as exc:
            raise self._command_error(cmd, resolved_args, exc) from exc
        finally:
            self.context.pop(FRAME_KEY, None)

        elapsed_ms = (time.perf_counter() - t0) * 1000
        stats = self.context["stats"]
        stats["commands_executed"] += 1
        stats["total_ms"] += elapsed_ms
        stats["command_times"].setdefault(cmd.name, []).append(elapsed_ms)
        if self.profiler is not None:
            entry = self._entry_file()
            self.profiler.record(None if cmd.file in (None, entry) else cmd.file,
                                 cmd.line, cmd.name, elapsed_ms, self.image)
        self.after_command(cmd, elapsed_ms)

        if self.verbose:
            img_raw, _ = unwrap(self.image) if self.image is not None else (None, {})
            shape_str  = str(getattr(img_raw, "shape", "—"))
            depth_str  = str(getattr(img_raw, "dtype", "—"))
            size_str   = size_text(img_raw.nbytes) if img_raw is not None else "—"
            args_str   = " ".join(short_repr(a) for a in resolved_args)
            peak       = peak_rss_bytes()
            peak_str   = "" if peak is None else f"  peak {peak / MIB:.0f} MB"
            print(f"  {'✓':2} {cmd.name:<24} {args_str:<20} "
                  f"{shape_str:<18} {depth_str:<8} {size_str:>9} {elapsed_ms:6.1f} ms{peak_str}")

    @staticmethod
    def _words_at(info: Any, positional: List[str], index: int) -> Tuple[str, ...]:
        if info is None or index >= len(positional):
            return ()
        return info.choices.get(positional[index], ())

    def _bind_named(self, cmd: Command, bind, info: Any = None) -> List[Any]:
        """Resolve the named values of *cmd* and place them with ``bind(named)``.

        A binding error points at the offending name when there is one.
        """
        named = {key: self._resolve(value, info.choices.get(key, ()) if info is not None else ())
                 for key, value in cmd.named.items()}
        try:
            return bind(named)
        except ArgumentError as exc:
            at = cmd.name_locs.get(exc.argument)
            node = SourceLoc(cmd.file, *at) if at else cmd
            raise self._error(str(exc), node) from None

    def _confine_args(self, name: str, args: List[Any]) -> List[Any]:
        """Run the command's declared path arguments through the path guard."""
        guard = self.path_guard
        if guard is None:
            return args
        info = self.registry.get_info(name)
        if info.undeclared_paths:
            raise PathConfinementError(
                f"[{info.name}] parameter '{info.undeclared_paths[0]}' looks like a path but "
                f"the command does not declare it with paths=...; refused for {guard.area}")
        args = list(args)
        for index, mode, default in info.path_slots():
            if index == len(args) and isinstance(default, str):
                args.append(default)     # an omitted optional path is still a path
            if index < len(args):
                try:
                    args[index] = guard.resolve(str(args[index]), mode, info.write_extensions)
                except PathConfinementError as exc:
                    raise PathConfinementError(f"[{info.name}] {exc}") from None
        return args

    def _shift_positions(self, name: str, args: List[Any]) -> List[Any]:
        """Inside a FRAME, move the command's declared position arguments by the frame origin."""
        if not self.origins.in_frame:
            return args
        info = self.registry.get_info(name)
        if info.undeclared_points:
            raise CommandError(
                info.name, f"parameter '{info.undeclared_points[0]}' looks like a position "
                           "but the command does not declare it with points=...; refused inside FRAME")
        frame = self.origins.current
        if not frame.rotated:
            return info.shifted(args, frame.x, frame.y)
        if info.rotation == FOLLOWS_AS_FRAME:
            self.context[FRAME_KEY] = frame
            return args
        if not info.has_position(args):
            return args
        if info.rotation != FOLLOWS_AS_POINTS:
            raise CommandError(info.name, self._refusal(
                "takes an axis-aligned region", frame, line=self.origins.entries[-1].line))
        try:
            return info.turned(args, frame)
        except ValueError as exc:
            raise CommandError(info.name, str(exc)) from None

    def _refusal(self, what: str, frame: Any, line: int) -> str:
        """Why a command cannot run in a rotated FRAME, and what to do about it."""
        follows = sorted(i.name for i in self.registry.list_info()
                         if i.rotation in (FOLLOWS_AS_POINTS, FOLLOWS_AS_FRAME))
        return (f"{what}, so it cannot run inside the rotated FRAME of line {line} "
                f"(angle {frame.angle:g}). Level the picture with ROTATE first, or put the "
                f"command outside the FRAME. Commands that follow it: {', '.join(follows)}.")

    def _command_error(self, cmd: Command, args: List[Any], exc: Exception) -> PixRuntimeError:
        where = f"line {cmd.line}"
        if cmd.col:
            where += f", col {cmd.col}"
        if cmd.file:
            where += f" in {cmd.file}"
        msg = (f"[PixLang] Error at {where} "
               f"({cmd.name} {' '.join(short_repr(a) for a in args)}): {exc}")
        return self._error(msg, cmd, raw=True)

    def _resolve(self, value: Any, words: Tuple[str, ...] = ()) -> Any:
        """Resolve a command argument (legacy: bare word = variable or string).

        *words* are the choices of the parameter the value goes to: a bare word
        among them is that word even when a variable is called the same.
        """
        if isinstance(value, BareIdent):
            if value.name.lower() in words:
                return value.name
            found, v = self._lookup(value.name)
            if found:
                self._note_nan(value.name, v)
            return v if found else value.name
        if isinstance(value, Expr):
            v = self._eval(value)
            if isinstance(v, Ref):
                v = self._deref(v, value)
            return v
        return value

    def _call_function(self, fn: FuncDef, qual: str, args: List[Any], node: Any) -> Any:
        required = len(fn.required)
        if not required <= len(args) <= len(fn.params):
            count = (str(required) if required == len(fn.params)
                     else f"{required} to {len(fn.params)}")
            missing = (f", missing '{fn.required[len(args)]}'" if len(args) < required else "")
            raise self._error(
                f"{fn.name}() takes {count} argument"
                f"{'s' if len(fn.params) != 1 else ''} ({fn.signature}), "
                f"got {len(args)}{missing}", node)
        args = list(args) + [self._eval(fn.defaults[p]) for p in fn.params[len(args):]]
        if len(self._frames) > self.MAX_CALL_DEPTH:
            raise self._error(f"maximum call depth ({self.MAX_CALL_DEPTH}) exceeded "
                              f"calling {fn.name} — runaway recursion?", node)
        frame = _Frame(fn.name, self.program.func_units.get(qual), top=False,
                       call_node=node, func=fn)
        frame.locals = dict(zip(fn.params, args))
        saved_image = self.image
        self._frames.append(frame)
        result = None
        # what the body reads is its own business; the caller's condition is judged on the returned value
        caller_reads, self._nan_reads = self._nan_reads, None
        try:
            self._exec_block(fn.body)
        except _ReturnSignal as ret:
            result = ret.value
        finally:
            self._frames.pop()
            self._nan_reads = caller_reads
        if fn.is_command:
            if result is not None:
                self.image = self._as_image(result, node)
            return self.image
        self.image = saved_image
        return result

    def _do_return(self, stmt: ReturnStmt) -> None:
        value = None if stmt.value is None else self._eval(stmt.value)
        raise _ReturnSignal(value)

    def _do_global(self, stmt: GlobalStmt) -> None:
        frame = self._frame
        if frame.top:
            return
        for name in stmt.names:
            frame.globals_declared.add(name)
            frame.locals.pop(name, None)

    def _do_noop(self, stmt: Any) -> None:
        """FUNC / IMPORT are handled by the linker."""

    def check_include_path(self, inc_path: Path, stmt: IncludeStmt) -> None:
        """Hook for embedders to restrict which files INCLUDE may read."""

    def include_error(self, exc: SyntaxError, stmt: IncludeStmt) -> BaseException:
        """Hook: the exception to raise when an INCLUDEd file does not parse."""
        return exc

    @property
    def include_depth(self) -> int:
        """Number of INCLUDEd files currently executing (0 in the entry file)."""
        return len(self._include_stack)

    def _do_include(self, stmt: IncludeStmt) -> None:
        try:
            self._include_file(stmt)
        except SyntaxError as exc:
            replacement = self.include_error(exc, stmt)
            if replacement is exc:
                raise
            raise replacement from exc

    def _include_file(self, stmt: IncludeStmt) -> None:
        from pixlang.parser import parse as _parse

        if stmt.file:
            base = Path(stmt.file).parent
        else:
            base = self.pipeline_path.parent if self.pipeline_path else (
                self.path_guard.base_dir if self.path_guard else Path("."))
        inc_path = (base / stmt.path).resolve()
        key = str(inc_path)

        self.check_include_path(inc_path, stmt)
        if not inc_path.exists():
            raise self._error(f"[INCLUDE] File not found: '{inc_path}'", stmt)
        if key in self._include_stack:
            root = [str(self.pipeline_path.resolve())] if self.pipeline_path else []
            chain = " → ".join(Path(p).name for p in root + self._include_stack + [key])
            raise self._error(f"[INCLUDE] cycle detected: {chain}", stmt)
        from pixlang.linker import oversize_message
        problem = oversize_message(inc_path)
        if problem:
            raise self._error(f"[INCLUDE] {problem}", stmt)
        if self.verbose:
            print(f"  ⤵  INCLUDE {escape_controls(str(stmt.path))}")

        sub = _parse(read_source(inc_path), filename=key)
        stmts = self._get_linker().extend(self.program, self._frame.unit, sub, key)
        self._include_stack.append(key)
        try:
            self._exec_block(stmts)
        finally:
            self._include_stack.pop()

    def _image_subject(self, name: str, node: Any, label: str = "ASSERT") -> Any:
        if self.image is None:
            raise self._error(f"[{label}] No image loaded", node)
        img, meta = unwrap(self.image)
        if name == "width":
            return img.shape[1]
        if name == "height":
            return img.shape[0]
        if name == "channels":
            return img.shape[2] if len(img.shape) == 3 else 1
        if name == "depth":
            return int(img.dtype.itemsize) * memory.BITS_PER_BYTE
        if name == "min":
            return memory.to_python(img.min())
        if name == "max":
            return memory.to_python(img.max())
        if name == "contour_count":
            return len(meta.get("contours", []))
        if name == "detection_count":
            return len(meta.get("detections", []))
        if name == "ndim":
            return img.ndim
        raise self._error(
            f"[{label}] Unknown subject '{name}'. "
            f"Valid: {', '.join(IMAGE_SUBJECTS)} (or a variable)", node)

    def _judge(self, cond: Any, node: Any) -> Tuple[bool, List[Any], Optional[str]]:
        """Evaluate an ASSERT / CHECK condition once.

        Returns the verdict and the comparison operands, every one evaluated
        so a report can show the actual value next to its limits. The third
        item says why the condition cannot be trusted when a NaN took part:
        `!=` and `not (a > 6)` are true for NaN, so such a condition fails
        whatever it evaluates to. The NaN is noted where a value is compared or
        tested, so it is seen however deep in `not` / `and` / `or` it sits.
        """
        outer, self._nan_reads = self._nan_reads, []
        try:
            passed, operands, nodes = self._evaluate_condition(cond)
        finally:
            reads, self._nan_reads = self._nan_reads, outer
        names = list(dict.fromkeys(reads))
        if not names:
            return passed, operands, None
        return False, operands, self._not_a_number(dict.fromkeys(names))

    def _holds(self, cond: Any) -> bool:
        """Truth of an IF / ELIF / WHILE condition; false whenever a NaN took part.

        The same rule CHECK applies, so that `IF $m != 1` and `IF not ($m > 1)`
        do not run for a measurement that is missing.
        """
        outer, self._nan_reads = self._nan_reads, []
        try:
            value = self._truth(self._eval(cond), cond)
        finally:
            reads, self._nan_reads = self._nan_reads, outer
        return value and not reads

    def _not_a_number(self, names: Iterable[str]) -> str:
        reasons = self.context.get("missing_reasons", {})
        parts = [f"{name} ({reasons[name]})" if name in reasons else name for name in names]
        return "operand is not a number: " + ", ".join(parts)

    def _evaluate_condition(self, cond: Any) -> Tuple[bool, List[Any], List[Any]]:
        if isinstance(cond, Binary) and cond.op in memory._COMPARE:
            left = self._eval(cond.left)
            right = self._eval(cond.right)
            self._note_nan_value(left, cond.left)
            self._note_nan_value(right, cond.right)
            return (self._truth(memory.compare(cond.op, left, right), cond), [left, right],
                    [cond.left, cond.right])
        if isinstance(cond, Chain):
            values = [self._plain(self._eval(o), allow_ref=True) for o in cond.operands]
            for value, operand in zip(values, cond.operands):
                self._note_nan_value(value, operand)
            for op, a, b in zip(cond.ops, values, values[1:]):
                try:
                    result = memory.compare(op, a, b)
                except (TypeError, ValueError) as exc:
                    raise self._error(f"{exc} (in '{expr_source(cond)}')", cond)
                if not self._truth(result, cond):
                    return False, values, list(cond.operands)
            return True, values, list(cond.operands)
        return self._truth(self._eval(cond), cond), [], []

    def _interpolate(self, text: str, node: Any) -> str:
        try:
            return interpolate(text, self._lookup, lambda v: short_repr(v, escape=False))
        except TemplateError as exc:
            raise self._error(f"message cannot be formatted: {exc}", node) from None

    def _recorded_operands(self, operands: List[Any]) -> Tuple[Any, ...]:
        out = []
        for value in operands:
            value = memory.to_python(self._plain(value, allow_ref=True))
            out.append(value if isinstance(value, (bool, int, float, str)) else short_repr(value))
        return tuple(out)

    def _do_assert(self, stmt: AssertStmt) -> None:
        cond = stmt.cond
        if cond is None:          # programmatically built node without a parsed condition
            cond = Binary(op=stmt.op,
                          left=BareIdent(name=stmt.subject, strict="assert",
                                         line=stmt.line, file=stmt.file),
                          right=stmt.expected, line=stmt.line, col=stmt.col, file=stmt.file)
        passed, operands, unusable = self._judge(cond, stmt)
        self.context["checks_evaluated"] += 1
        comparison = isinstance(cond, Binary) and cond.op in memory._COMPARE
        actual = operands[0] if comparison else None
        if comparison:
            desc = f"{_cond_text(cond.left)} {cond.op} {display_value(operands[1], operands)}"
        else:
            desc = stmt.cond_text or expr_source(cond)

        if self.verbose:
            tick = "✓" if passed else "✗"
            got = f"  (actual={display_value(actual, operands)})" if actual is not None else ""
            print(f"  {tick}  ASSERT {escape_controls(desc)}{got}  {'OK' if passed else 'FAIL'}")

        if not passed:
            message = self._interpolate(stmt.message, stmt)
            custom = f" — {message}" if message else ""
            got = f", but got {display_value(actual, operands)}" if actual is not None else ""
            if unusable:
                got = f", but {unusable}"
            self._record(Check(
                text=stmt.cond_text or desc, passed=False,
                message=(f"{unusable} — {message}" if unusable and message
                         else message or unusable or f"{desc}{got}"),
                operands=self._recorded_operands(operands),
                line=stmt.line, file=stmt.file))
            raise PixAssertionError(
                f"[ASSERT] Pipeline assertion failed (line {stmt.line}): "
                f"{desc}{got}{custom}",
                line=stmt.line, col=stmt.col, file=stmt.file, trace=self._trace(stmt))

    def _do_measure(self, stmt: MeasureStmt) -> None:
        value = self._eval(stmt.value)
        if isinstance(value, Ref):
            value = self._deref(value, stmt)
        value = memory.to_python(self._plain(value))
        if not isinstance(value, (bool, int, float, str)):
            raise self._error(
                f"[MEASURE] {stmt.name} must be a single value, got "
                f"{memory.type_name(value)}; read one element first, e.g. $buf[0]", stmt)
        self._assign(stmt.name, value)
        self._record(Measurement(stmt.name, value, stmt.unit, stmt.line, stmt.file))
        if self.verbose:
            print(f"  {'≡':2} MEASURE {stmt.name:<20} = {short_repr(value)} {escape_controls(stmt.unit)}".rstrip())

    def _do_check(self, stmt: CheckStmt) -> None:
        passed, operands, unusable = self._judge(stmt.cond, stmt)
        self.context["checks_evaluated"] += 1
        message = None
        if not passed:
            message = self._interpolate(stmt.message, stmt) or None
            if unusable:
                message = f"{unusable} — {message}" if message else unusable
        text = stmt.cond_text or expr_source(stmt.cond)
        self._record(Check(text, passed, message, self._recorded_operands(operands),
                           stmt.line, stmt.file))
        if self.verbose:
            print(f"  {'✓' if passed else '✗'}  CHECK {escape_controls(text)}  {'OK' if passed else 'FAIL'}")

    def _do_verdict(self, stmt: VerdictStmt) -> None:
        if not stmt.reject:
            return
        message = self._interpolate(stmt.message, stmt) or None
        self._record(Check("VERDICT FAIL", False, message, (), stmt.line, stmt.file))
        if self.verbose:
            print(f"  ✗  VERDICT FAIL  {escape_controls(message or '')}".rstrip())

    def _do_roi(self, stmt: RoiBlock) -> None:
        """Execute body commands on a cropped region, then paste result back."""
        if self.image is None:
            raise self._error(f"[ROI] No image loaded (line {stmt.line})", stmt)

        img, meta = unwrap(self.image)
        try:
            x, y, w, h = (int(self._resolve(v)) for v in (stmt.x, stmt.y, stmt.w, stmt.h))
        except (TypeError, ValueError) as exc:
            raise self._error(f"[ROI] coordinates must be integers ({exc})", stmt)

        frame = self.origins.current
        if self.origins.in_frame and frame.rotated:
            raise self._error("[ROI] " + self._refusal(
                "cuts an axis-aligned region", frame, line=self.origins.entries[-1].line), stmt)
        dx, dy = self.origins.offset
        x, y = x + whole_pixels(dx), y + whole_pixels(dy)

        ih, iw = img.shape[:2]
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(iw, x + w), min(ih, y + h)
        if x2 <= x1 or y2 <= y1:
            region = ",".join(clip(str(v), ROI_VALUE_DISPLAY) for v in (x, y, w, h))
            raise self._error(
                f"[ROI] Region {region} is outside image bounds "
                f"{iw}×{ih} (line {stmt.line})", stmt)

        if self.verbose:
            print(f"  ⌗  ROI {x1},{y1} → {x2},{y2} ({x2-x1}×{y2-y1})")

        region = img[y1:y2, x1:x2].copy()
        roi_image = wrap(region)
        # coordinates of the whole image mean nothing inside the crop
        roi_image.update({k: v for k, v in meta.items() if k not in GEOMETRIC_META_KEYS})

        whole_image = self.image
        self.image = roi_image
        leaving: Optional[_Signal] = None
        finished = False
        try:
            with self.origins.region(stmt.line, stmt.file):
                try:
                    self._exec_block(stmt.body)
                except _Signal as sig:
                    # BREAK, CONTINUE and RETURN end the block early; the region is
                    # pasted back as if the body had finished, then the signal goes on
                    leaving = sig
            finished = True
        finally:
            if not finished:
                self.image = whole_image    # an error must not leave the crop as the image
        processed_region, processed_meta = unwrap(self.image)

        canvas = img.copy()
        canvas, processed_region = _fit_channels(canvas, processed_region)
        resized = processed_region.shape[:2] != (y2 - y1, x2 - x1)
        if resized:
            import cv2
            processed_region = cv2.resize(
                processed_region, (x2 - x1, y2 - y1), interpolation=cv2.INTER_LINEAR)
        canvas[y1:y2, x1:x2] = processed_region

        result = wrap(canvas)
        result.update(meta)
        found = {k: v for k, v in processed_meta.items() if k in GEOMETRIC_META_KEYS}
        result.update({k: v for k, v in processed_meta.items() if k not in found})
        if found and not resized:
            result.update(translate_geometry(found, x1, y1))
        self.image = result
        if leaving is not None:
            raise leaving

    def _do_frame(self, stmt: FrameBlock) -> None:
        outer, self._nan_reads = self._nan_reads, []
        try:
            x, y, angle = (memory.to_python(self._resolve(v)) for v in (stmt.x, stmt.y, stmt.angle))
        finally:
            reads, self._nan_reads = self._nan_reads, outer
        finite = [isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                  for v in (x, y, angle)]
        why = f"; {self._not_a_number(dict.fromkeys(reads))}" if reads else ""
        if not (finite[0] and finite[1]):
            raise self._error(f"[FRAME] the origin must be two finite numbers, got "
                              f"x={short_repr(x)} y={short_repr(y)}{why}", stmt)
        if not finite[2]:
            raise self._error(f"[FRAME] the angle must be a finite number of degrees, got "
                              f"{short_repr(angle)}{why}", stmt)
        ox, oy = self.origins.current.to_image(x, y)
        if not (math.isfinite(ox) and math.isfinite(oy)):
            raise self._error(f"[FRAME] the origin must stay finite, but adding "
                              f"x={short_repr(x)} y={short_repr(y)} to the enclosing frames "
                              f"overflows", stmt)
        with self.origins.frame(x, y, stmt.line, stmt.file, angle):
            self._exec_block(stmt.body)

    def _slots(self) -> Dict[str, Any]:
        return self.context["checkpoints"]

    def live_buffers(self) -> Dict[int, int]:
        """Bytes of every array the run holds (buffers, variables, the image, expression temporaries), by owner."""
        held: Dict[int, int] = {}

        def add(value: Any) -> None:
            if isinstance(value, np.ndarray):
                owner = owner_of(value)
                held[id(owner)] = owner.nbytes

        for entry in self._slots().values():
            add(memory.slot_array(entry))
        for value in self.context["vars"].values():
            add(value)
        for frame in self._frames:
            for scope in (frame.locals, *frame.scopes):
                for value in scope.values():
                    add(value)
        add(unwrap(self.image)[0] if self.image is not None else None)
        for value in self._pending:
            add(value)
        return held

    def _slot_array(self, name: str) -> Optional[np.ndarray]:
        entry = self._slots().get(name)
        return memory.slot_array(entry) if entry is not None else None

    def _put_slot(self, name: str, arr: np.ndarray) -> None:
        gens = self.context["buffer_gen"]
        gens[name] = gens.get(name, 0) + 1
        self.context["buffer_freed"].pop(name, None)
        self._slots()[name] = memory.make_slot_entry(arr)

    def _do_alloc(self, stmt: AllocStmt) -> None:
        w = self._int_count(self._resolve(stmt.width), "ALLOC width", stmt)
        h = self._int_count(self._resolve(stmt.height), "ALLOC height", stmt)
        c = self._int_count(self._resolve(stmt.channels), "ALLOC channels", stmt)
        if w <= 0 or h <= 0 or c <= 0:
            raise self._error(f"[ALLOC] dimensions must be > 0, got {w}×{h}×{c}", stmt)
        dt = memory.dtype_of(stmt.dtype)
        check_array("ALLOC", h, w, c, dt.itemsize)
        fill = self._plain(self._resolve(stmt.fill))
        shape = (h, w) if c == 1 else (h, w, c)
        arr = np.zeros(shape, dtype=dt)
        arr[...] = memory.store_cast(arr, fill)
        self._put_slot(stmt.name, arr)
        if self.verbose:
            print(f"  ▣  ALLOC {stmt.name} {shape} {stmt.dtype}  ({arr.nbytes} bytes)")

    def _do_buf(self, stmt: BufStmt) -> None:
        if stmt.value is None:
            if self.image is None:
                raise self._error("[BUF] No image loaded to store", stmt)
            arr = unwrap(self.image)[0]
        else:
            arr = self._plain(self._eval(stmt.value))
        if not isinstance(arr, np.ndarray):
            raise self._error(f"[BUF] value must be a buffer/image, got "
                              f"{memory.type_name(arr)}", stmt)
        check_live("BUF", arr.nbytes, (arr,))
        self._put_slot(stmt.name, arr.copy())
        if self.verbose:
            print(f"  ▣  BUF {stmt.name} {arr.shape} {memory.dtype_name(arr.dtype)}")

    def _do_use(self, stmt: UseStmt) -> None:
        value = self._plain(self._eval(stmt.value))
        if isinstance(value, str):
            raise self._error(f"[USE] no buffer or variable named '{value}'", stmt)
        self.image = self._as_image(value, stmt)

    def _do_free(self, stmt: FreeStmt) -> None:
        slots = self._slots()
        for name in stmt.names:
            if name not in slots:
                if name in self.context["buffer_freed"]:
                    raise self._error(f"[FREE] double free of buffer '{name}' (already "
                                      f"freed at line {self.context['buffer_freed'][name]})", stmt)
                raise self._error(f"[FREE] no buffer named '{name}'", stmt)
            del slots[name]
            gens = self.context["buffer_gen"]
            gens[name] = gens.get(name, 0) + 1
            self.context["buffer_freed"][name] = stmt.line

    def _do_with(self, stmt: WithBlock) -> None:
        target = stmt.target
        ref = None
        if isinstance(target, Unary) and target.op == "*":
            ref = self._eval(target.operand)
            if not isinstance(ref, Ref):
                raise self._error("WITH *p needs a pointer", target)
            view = self._deref(ref, target)
        else:
            value = self._eval(target)
            if isinstance(value, Ref):
                ref = value
            view = self._deref(value, target) if isinstance(value, Ref) else value
        if not isinstance(view, np.ndarray) or view.ndim < 2:
            raise self._error("WITH needs a 2-D region (pointer to a buffer slice)", stmt)

        saved = self.image
        self.image = wrap(view.copy())
        leaving: Optional[_Signal] = None
        try:
            with self.origins.region(stmt.line, stmt.file):
                try:
                    self._exec_block(stmt.body)
                except _Signal as sig:
                    leaving = sig       # the region is written back before it goes on
            result, _meta = unwrap(self.image)
        finally:
            produced = self.image
            self.image = saved
        if not isinstance(result, np.ndarray):
            raise self._error("WITH body did not produce an image", stmt)
        if ref is not None:
            self._check_ref(ref, stmt)      # the body may have freed or replaced the buffer
        _, result = _fit_channels(view, result, promote_canvas=False)
        if result.shape[:2] != view.shape[:2]:
            import cv2
            result = cv2.resize(result, (view.shape[1], view.shape[0]),
                                interpolation=cv2.INTER_LINEAR)
            if result.ndim < view.ndim:
                result = result.reshape(view.shape)
        view[...] = memory.store_cast(view, result)
        del produced
        if leaving is not None:
            raise leaving

    def _make_ref(self, node: Any, at: Any) -> Ref:
        """``&name`` / ``&name[...]`` → pointer."""
        target, indices = node, []
        if isinstance(node, Index):
            target, indices = node.target, node.indices
        if isinstance(target, BareIdent) and target.name == "_":
            raise self._error("cannot take the address of _ (store it with BUF first)", at)
        idx = self._eval_indices(indices) if indices else ()
        if isinstance(target, BareIdent):
            found, value = self._lookup(target.name)
            if not found or isinstance(value, str):
                arr = self._slot_array(target.name)
                if arr is None:
                    raise self._error(f"cannot take the address of '{target.name}': "
                                      "no such buffer", at)
                ref = Ref(target.name, self.context["buffer_gen"].get(target.name, 0),
                          idx, arr, at.line)
                self._deref(ref, at)            # validates the index
                return ref
            base = value
        else:
            base = self._eval(target)
        if isinstance(base, Ref):
            view = self._deref(base, at)
            ref = Ref(base.slot, base.gen, base.index, base.base, at.line, base.root)
            if idx:
                # Pointer to a sub-region of a pointed region: compose via view, and
                # keep the parent's slot and generation so FREE and re-ALLOC reach it
                ref = Ref(base.slot, base.gen, idx, view, at.line,
                          base.root if base.root is not None else base.base)
            self._deref(ref, at)
            return ref
        if isinstance(base, np.ndarray):
            ref = Ref(None, 0, idx, base, at.line)
            self._deref(ref, at)
            return ref
        raise self._error(f"cannot take the address of {memory.type_name(base)} "
                          f"'{expr_source(node)}'", at)

    def _check_ref(self, ref: Ref, node: Any) -> None:
        if ref.slot is None:
            return
        freed = self.context["buffer_freed"].get(ref.slot)
        current = self._slot_array(ref.slot)
        gen = self.context["buffer_gen"].get(ref.slot, 0)
        line = getattr(node, "line", 0)
        if current is None and freed is not None:
            raise self._error(
                f"use-after-free (line {line}): pointer {ref.describe()} (taken at line "
                f"{ref.line}) refers to buffer '{ref.slot}' freed at line {freed}", node)
        root = ref.base if ref.root is None else ref.root
        if current is None or gen != ref.gen or current is not root:
            raise self._error(
                f"dangling pointer (line {line}): buffer '{ref.slot}' was reallocated "
                f"after the pointer was taken at line {ref.line}", node)

    def _deref(self, ref: Ref, node: Any) -> np.ndarray:
        self._check_ref(ref, node)
        try:
            return ref.raw_view()
        except IndexError as exc:
            raise self._error(f"pointer index out of bounds: {ref.describe()} for buffer "
                              f"of shape {ref.base.shape} ({exc})", node)

    def _eval_indices(self, indices: List[Any]) -> tuple:
        out = []
        for item in indices:
            if isinstance(item, Slice):
                parts = []
                for p in (item.start, item.stop, item.step):
                    parts.append(None if p is None else self._index_int(self._eval(p), item))
                out.append(slice(*parts))
            else:
                out.append(self._index_int(self._eval(item), item))
        return tuple(out)

    def _index_int(self, v: Any, node: Any) -> int:
        v = memory.to_python(v)
        if isinstance(v, bool) or not isinstance(v, int):
            raise self._error(f"index must be an integer, got {memory.type_name(v)} {v!r}", node)
        return v

    def _eval(self, node: Any) -> Any:
        if not isinstance(node, Expr):
            return node
        method = self._EVAL.get(type(node))
        return method(self, node)

    def _ev_literal(self, node: Literal) -> Any:
        return node.value

    def _ev_varref(self, node: VarRef) -> Any:
        found, value = self._lookup(node.var_name)
        if not found:
            avail = ", ".join("$" + k for k in self._visible_names()) or "(none)"
            raise self._error(f"Undefined variable '${node.var_name}'. Available: {avail}"
                              f"{self._undefined_hint(node.var_name)}", node)
        self._note_nan(node.var_name, value)
        return value

    def _undefined_hint(self, name: str) -> str:
        """What usually defines *name*, for the names whose cause is not a typo."""
        if name.endswith(("_mm", "_mm2")) and not self._lookup(SCALE_VARIABLE)[0]:
            return (f". {name} is a calibrated result, and {SCALE_VARIABLE} is not set: "
                    f"run CALIBRATE <mm_per_px> or SET {SCALE_VARIABLE} <value> first")
        if name == DEFAULT_INPUT_VARIABLE:
            return (f". `pixlang test` sets ${name} for each image; for `pixlang run` "
                    f"pass --var {name}=path/to/image.png")
        return ""

    def _note_nan(self, name: str, value: Any) -> None:
        if self._nan_reads is not None and _is_nan(value):
            self._nan_reads.append(name)

    def _note_nan_value(self, value: Any, node: Any) -> None:
        """Note a NaN operand that is computed; a variable was noted when it was read."""
        if not isinstance(node, (VarRef, BareIdent)):
            self._note_nan(expr_source(node), value)

    def _ev_bare(self, node: BareIdent) -> Any:
        name = node.name
        found, value = self._lookup(name)
        if found:
            self._note_nan(name, value)
            return value
        if name == "_":
            if self.image is None:
                raise self._error("_ (current image) is empty — LOAD or USE first", node)
            return unwrap(self.image)[0]
        arr = self._slot_array(name)
        if arr is not None:
            return arr
        if node.strict == "if":
            hint = (f" To compare the image property, write _.{name.lower()}."
                    if name.lower() in IMAGE_SUBJECTS else "")
            raise self._error(
                f"[IF] Variable '${name}' is not defined (line {node.line}). Use SET first."
                f"{hint}", node)
        if node.strict in SUBJECT_STATEMENTS:
            label = node.strict.upper()
            if name.lower() in IMAGE_SUBJECTS:
                return self._image_subject(name.lower(), node, label)
            raise self._error(
                f"[{label}] Unknown subject '{name}'. "
                f"Valid: {', '.join(IMAGE_SUBJECTS)} (or a variable)", node)
        if name in self.context["buffer_freed"]:
            raise self._error(f"use-after-free (line {node.line}): buffer '{name}' was "
                              f"freed at line {self.context['buffer_freed'][name]}", node)
        return name          # legacy: bare word is a string literal

    def _ev_unary(self, node: Unary) -> Any:
        if node.op == "&":
            return self._make_ref(node.operand, node)
        if node.op == "*":
            ref = self._eval(node.operand)
            if not isinstance(ref, Ref):
                raise self._error(f"cannot dereference {memory.type_name(ref)} "
                                  f"'{expr_source(node.operand)}' (not a pointer)", node)
            view = self._deref(ref, node)
            return memory.to_python(view) if view.ndim == 0 else view
        value = self._plain(self._eval(node.operand))
        if isinstance(value, np.ndarray) and node.op != "not":
            check_result("expression", value.size, value.itemsize, (value,))
        if node.op == "not":
            return not self._truth(value, node) if not isinstance(value, np.ndarray) \
                else np.logical_not(value)
        try:
            return memory.unary(node.op, value)
        except (TypeError, ValueError) as exc:
            raise self._error(str(exc), node)

    def _ev_binary(self, node: Binary) -> Any:
        op = node.op
        if op in ("and", "or"):
            left = self._eval(node.left)
            lt = self._truth(left, node.left)
            if op == "and" and not lt:
                return left
            if op == "or" and lt:
                return left
            return self._eval(node.right)
        left = self._plain(self._eval(node.left), allow_ref=op in ("==", "!="))
        self._pending.append(left)       # still alive while the right side is evaluated
        try:
            right = self._plain(self._eval(node.right), allow_ref=op in ("==", "!="))
        finally:
            self._pending.pop()
        if op in memory._COMPARE:
            self._note_nan_value(left, node.left)
            self._note_nan_value(right, node.right)
        try:
            if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
                count, itemsize = memory.binop_size(op, left, right)
                check_result("expression", count, itemsize, (left, right))
            return memory.binop(op, left, right)
        except (TypeError, ValueError, ZeroDivisionError, OverflowError) as exc:
            raise self._error(f"{exc} (in '{expr_source(node)}')", node)

    def _ev_chain(self, node: Chain) -> Any:
        left = self._plain(self._eval(node.operands[0]), allow_ref=True)
        self._note_nan_value(left, node.operands[0])
        result = True
        for op, operand in zip(node.ops, node.operands[1:]):
            right = self._plain(self._eval(operand), allow_ref=True)
            self._note_nan_value(right, operand)
            try:
                result = memory.binop(op, left, right)
            except (TypeError, ValueError) as exc:
                raise self._error(f"{exc} (in '{expr_source(node)}')", node)
            if not self._truth(result, node):
                break
            left = right
        return result

    def _ev_index(self, node: Index) -> Any:
        target = self._eval(node.target)
        if isinstance(target, Ref):
            target = self._deref(target, node)
        idx = self._eval_indices(node.indices)
        if isinstance(target, np.ndarray):
            try:
                value = target[idx]
            except IndexError as exc:
                raise self._error(f"index out of bounds: {expr_source(node)} for buffer "
                                  f"of shape {target.shape} ({exc})", node)
            if isinstance(value, np.ndarray):
                return value.copy()           # slices are values; use & for a live view
            return memory.to_python(value)
        if isinstance(target, (str, tuple, list)):
            try:
                return target[idx[0] if len(idx) == 1 else idx]
            except (IndexError, TypeError) as exc:
                raise self._error(f"bad index {expr_source(node)}: {exc}", node)
        raise self._error(f"'{expr_source(node.target)}' is not indexable "
                          f"({memory.type_name(target)})", node)

    def _ev_attr(self, node: Attr) -> Any:
        if node.name in IMAGE_ONLY_SUBJECTS and isinstance(node.target, BareIdent) \
                and node.target.name == "_" and not self._lookup("_")[0]:
            return self._image_subject(node.name, node)
        target = self._eval(node.target)
        if isinstance(target, Ref):
            view = self._deref(target, node)
            if node.name == "offset":
                return view.__array_interface__["data"][0] - \
                    target.base.__array_interface__["data"][0]
            target = view
        if isinstance(target, np.ndarray):
            try:
                return memory.buffer_attr(target, node.name)
            except AttributeError as exc:
                raise self._error(str(exc), node)
        if isinstance(target, str) and isinstance(node.target, BareIdent):
            raise self._error(f"'{node.target.name}' is not a buffer or variable "
                              f"(cannot read .{node.name})", node)
        raise self._error(f"{memory.type_name(target)} has no attribute '{node.name}'", node)

    def _ev_call(self, node: Call) -> Any:
        args = [self._plain(self._eval(a)) for a in node.args]
        qual = self.program.lookup(self._frame.unit, node.func) if self.program else None
        if qual is not None:
            fn = self.program.functions[qual]
            if fn.is_command:
                raise self._error(f"command FUNC '{fn.name}' cannot be used in an "
                                  "expression", node)
            return self._call_function(fn, qual, args, node)
        builtin = BUILTIN_FUNCTIONS.get(node.func)
        if builtin is None:
            import difflib
            pool = list(BUILTIN_FUNCTIONS) + (
                list(self.program.symbols.get(self._frame.unit, {})) if self.program else [])
            close = difflib.get_close_matches(node.func, pool, n=3, cutoff=0.6)
            hint = f" Did you mean: {', '.join(close)}?" if close else ""
            raise self._error(f"Unknown function '{node.func}'.{hint}", node)
        try:
            return builtin(*args)
        except TypeError as exc:
            msg = str(exc).replace(f"_{node.func.lower()}() ", "")
            raise self._error(f"{node.func}(): {msg}", node)
        except (ValueError, ZeroDivisionError, OverflowError) as exc:
            raise self._error(f"{node.func}(): {exc}", node)

    def _ev_astype(self, node: AsType) -> Any:
        value = self._eval(node.value)
        if isinstance(value, Ref):
            value = self._deref(value, node)
        if not isinstance(value, np.ndarray):
            raise self._error(f"AS {node.dtype} needs a buffer, got "
                              f"{memory.type_name(value)}", node)
        try:
            return memory.reinterpret(value, node.dtype)
        except ValueError as exc:
            raise self._error(str(exc), node)

    def _ev_slice(self, node: Slice) -> Any:
        raise self._error("a slice (a:b) is only valid inside [...]", node)

    def _plain(self, value: Any, allow_ref: bool = False) -> Any:
        """Unwrap image dicts; pointers must be dereferenced explicitly."""
        if isinstance(value, dict) and "_image" in value:
            return value["_image"]
        if isinstance(value, Ref) and not allow_ref:
            self._check_ref(value, self._current)
        return value

    def _truth(self, value: Any, node: Any) -> bool:
        self._note_nan_value(value, node)
        try:
            return memory.truth(value)
        except TypeError as exc:
            raise self._error(str(exc), node)

    def _as_image(self, value: Any, node: Any) -> Any:
        if isinstance(value, Ref):
            value = self._deref(value, node)
        if isinstance(value, dict) and "_image" in value:
            return value
        if not isinstance(value, np.ndarray):
            raise self._error(f"expected an image/buffer, got {memory.type_name(value)}", node)
        if value.dtype == np.bool_:
            return value.astype(np.uint8) * 255
        return value.copy()

    _HANDLERS = {
        SetVar: _do_set, IfBlock: _do_if, RepeatBlock: _do_repeat,
        WhileBlock: _do_while, ForBlock: _do_for, BreakStmt: _do_break,
        ContinueStmt: _do_continue, Command: _do_command,
        IncludeStmt: _do_include, AssertStmt: _do_assert, RoiBlock: _do_roi,
        FrameBlock: _do_frame,
        MeasureStmt: _do_measure, CheckStmt: _do_check, VerdictStmt: _do_verdict,
        WithBlock: _do_with, ReturnStmt: _do_return, GlobalStmt: _do_global,
        FuncDef: _do_noop, ImportStmt: _do_noop, AllocStmt: _do_alloc,
        BufStmt: _do_buf, UseStmt: _do_use, FreeStmt: _do_free,
    }

    _EVAL = {
        Literal: _ev_literal, VarRef: _ev_varref, BareIdent: _ev_bare,
        Unary: _ev_unary, Binary: _ev_binary, Chain: _ev_chain, Index: _ev_index, Attr: _ev_attr,
        Call: _ev_call, AsType: _ev_astype, Slice: _ev_slice,
    }


def _is_nan(value: Any) -> bool:
    return isinstance(value, (float, np.floating)) and value != value


def _cond_text(node: Any) -> str:
    text = expr_source(node)
    if isinstance(node, Binary) and text.startswith("(") and text.endswith(")"):
        text = text[1:-1]
    return text


def display_value(v: Any, compared: Sequence[Any] = ()) -> str:
    """Compact display of a value, in full when rounding would hide how it differs from *compared*.

    A measured 6.000000000000001 shown as 6 next to a limit of 6 explains
    nothing, so a float whose short text equals that of a different compared
    number is written with its shortest round-trip digits.
    """
    text = short_repr(v)
    if not isinstance(v, (float, np.floating)):
        return text
    numbers = (o for o in compared
               if isinstance(o, (int, float, np.number)) and not isinstance(o, bool))
    if any(o != v and short_repr(o) == text for o in numbers):
        return repr(float(v))
    return text


def _fit_channels(canvas: np.ndarray, region: np.ndarray, promote_canvas: bool = True):
    """Make *region* channel-compatible with *canvas* (gray ↔ BGR).

    ROI promotes a gray canvas to BGR ; WITH writes into a
    fixed buffer, so there the region is converted to gray instead.
    """
    import cv2
    if canvas.ndim == 2 and region.ndim == 3:
        if promote_canvas:
            canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
        else:
            region = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    elif canvas.ndim == 3 and region.ndim == 2:
        region = cv2.cvtColor(region, cv2.COLOR_GRAY2BGR)
        if canvas.shape[2] == 4:
            region = cv2.cvtColor(region, cv2.COLOR_BGR2BGRA)
    return canvas, region
