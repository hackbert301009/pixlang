# pixlang/commands/registry.py
"""
CommandRegistry — maps DSL keyword strings to Python callables.

Every registration records:
  - its *source* (builtin | plugin name | local file label), chosen by the author
  - its *origin* (the loader that registered it, e.g. ``local:/abs/x.plugins.py``),
    which lets a plugin loader unload/reload everything a file registered
  - a cached signature, from which ``usage``, ``params`` and argument
    coercion are derived
  - a ``category`` (I/O, Geometry, Color, ...) used by ``pixlang commands``
    and the editor

Conflict policy: a plugin cannot silently overwrite an existing command;
pass ``allow_override=True`` to explicitly shadow it. Unregistering the
shadowing command restores the previous one.

``invoke(name, image, args, ctx)`` is the single dispatch entry point used by
the executor. It performs arity checking (with a usage line) and coerces
arguments to the annotated parameter types (int / float / str / bool).
"""
from __future__ import annotations

import contextlib
import copy as _copy
import difflib
import inspect
import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .binding import ArgumentError, ParamSlot, bind_arguments
from .confine import DEFAULT_WRITE_EXTENSIONS, PATH_MODES, PATH_PARAM_NAMES
from .frames import POSITION_PARAM_NAMES, ROTATION_MODES, Frame, Point, as_number, whole_pixels

PRESERVES_GEOMETRY = "preserves"
CHANGES_GEOMETRY = "changes"
GEOMETRY_MODES = (PRESERVES_GEOMETRY, CHANGES_GEOMETRY)

# Metadata keys whose values are pixel coordinates (or counts of such things) of
# one particular image; they are meaningless once the pixel grid changes.
GEOMETRIC_META_KEYS = ("contours", "components", "component_count", "labels", "detections")

# The label image is as large as the region it was computed on, so it cannot be moved.
UNTRANSLATABLE_META_KEYS = ("labels",)

_SKIP_PARAMS = ("image", "_ctx")
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_PLACEHOLDER = re.compile(r"\{(\w+)\}")
_PARAM_DOC = re.compile(r"(\w+)(?:\s*\(([^)]*)\))?\s*:\s*(.*)$")
_TYPE_NAMES = {int: "int", float: "float", str: "str", bool: "bool"}
_TRUE = {"true", "yes", "on", "1"}
_FALSE = {"false", "no", "off", "0"}


@dataclass(frozen=True)
class ParamDoc:
    """What a docstring says about one parameter: a unit (``px``, ``deg``) and a sentence."""
    unit: str
    text: str


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip())


def split_param_docs(docstring: str) -> Tuple[str, Dict[str, ParamDoc]]:
    """The docstring without its ``Args:`` section, and that section as ``{name: ParamDoc}``.

    Each entry reads ``name (unit): sentence`` (the unit is optional); a
    deeper-indented line continues the sentence. The editor shows these when
    the user hovers an argument, so a sentence has to stand without the
    command's own description.
    """
    lines = inspect.cleandoc(docstring or "").splitlines()
    start = next((i for i, ln in enumerate(lines) if ln.strip() == "Args:"), None)
    if start is None:
        return "\n".join(lines), {}
    end = start + 1
    while end < len(lines) and (not lines[end].strip() or _indent(lines[end]) > _indent(lines[start])):
        end += 1
    docs: Dict[str, ParamDoc] = {}
    current, entry_indent = None, 0
    for ln in lines[start + 1:end]:
        if not ln.strip():
            continue
        m = _PARAM_DOC.match(ln.strip())
        if m and (current is None or _indent(ln) <= entry_indent):
            current, entry_indent = m.group(1), _indent(ln)
            docs[current] = ParamDoc((m.group(2) or "").strip(), m.group(3).strip())
        elif current is not None:
            docs[current] = ParamDoc(docs[current].unit, f"{docs[current].text} {ln.strip()}")
    return "\n".join(lines[:start] + lines[end:]).rstrip(), docs


@dataclass
class CommandInfo:
    name:   str
    fn:     Callable
    source: str   # "builtin" | plugin package name | "local:<path>"
    doc:    str = ""
    accepts_ctx: bool = False
    signature: Optional[inspect.Signature] = field(default=None, repr=False)
    category: str = ""
    origin: str = ""   # loader-level source used by unregister_source()
    paths: Dict[str, str] = field(default_factory=dict)   # parameter -> read|write|glob|template
    shadowed: Optional[CommandInfo] = field(default=None, repr=False)
    geometry: str = CHANGES_GEOMETRY   # see CommandRegistry.register
    defines: Tuple[str, ...] = ()   # variables the command writes, see CommandRegistry.register
    buffers: Tuple[str, ...] = ()   # buffer slots the command writes
    points: Optional[Tuple[Point, ...]] = None   # image positions, see CommandRegistry.register
    choices: Dict[str, Tuple[str, ...]] = field(default_factory=dict)   # parameter -> accepted words
    rotation: Optional[str] = None   # how the command follows a rotated FRAME, see CommandRegistry.register
    extensions: Optional[Tuple[str, ...]] = None   # file types a write path may have, see CommandRegistry.register

    @property
    def write_extensions(self) -> Tuple[str, ...]:
        """The file types an embedded run may write with this command."""
        return self.extensions if self.extensions is not None else DEFAULT_WRITE_EXTENSIONS

    def __repr__(self):
        return f"<CommandInfo {self.name!r} from={self.source!r}>"

    @property
    def _arg_params(self) -> List[inspect.Parameter]:
        if self.signature is None:
            return []
        return [
            p for name, p in self.signature.parameters.items()
            if name not in _SKIP_PARAMS
            and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD, p.VAR_POSITIONAL)
        ]

    @property
    def param_docs(self) -> Dict[str, ParamDoc]:
        """Per-parameter descriptions from the docstring's ``Args:`` section."""
        return split_param_docs(self.fn.__doc__ or "")[1]

    @property
    def arguments(self) -> List[inspect.Parameter]:
        """The parameters a pipeline can pass, in order (no image / _ctx)."""
        return self._arg_params

    @property
    def params(self) -> List[Tuple[str, str, Any]]:
        """``[(name, type_name, default_or_None), ...]`` excluding image/_ctx."""
        out = []
        for p in self._arg_params:
            tname = _type_name(p.annotation)
            if p.kind == p.VAR_POSITIONAL:
                out.append((f"*{p.name}", tname, None))
                continue
            default = None if p.default is inspect.Parameter.empty else p.default
            out.append((p.name, tname, default))
        return out

    def path_slots(self) -> List[Tuple[int, str, Any]]:
        """``(argument index, mode, default)`` for each declared path parameter."""
        slots = []
        for i, p in enumerate(self._arg_params):
            mode = self.paths.get(p.name)
            if mode is not None:
                default = None if p.default is inspect.Parameter.empty else p.default
                slots.append((i, mode, default))
        return slots

    def written_names(self, values: Sequence[Optional[str]],
                      named: Optional[Mapping[str, Optional[str]]] = None
                      ) -> Tuple[List[str], List[str]]:
        """``(variables, buffers)`` this call writes, given its argument values in order.

        A ``{param}`` placeholder takes the value of that parameter (its default
        when the call leaves it out). A value that is ``None`` or not a valid name
        leaves the placeholder in the result, so callers can tell the name is
        only known as a pattern. ``named`` holds the values given by name.
        """
        named = named or {}
        bound = {}
        for i, p in enumerate(self._arg_params):
            if i < len(values):
                value = values[i]
            elif p.name in named:
                value = named[p.name]
            else:
                value = None if p.default is inspect.Parameter.empty else p.default
            bound[p.name] = value if isinstance(value, str) and _NAME.fullmatch(value) else None

        def expand(name: str) -> str:
            return _PLACEHOLDER.sub(
                lambda m: bound[m.group(1)] or m.group(0), name)

        return [expand(n) for n in self.defines], [expand(n) for n in self.buffers]

    def point_slots(self) -> List[Tuple[int, int, Any]]:
        """``(argument index, axis, default)`` of each declared position parameter, in argument order."""
        slots = []
        for pair in self.points or ():
            for axis, name in enumerate(pair):
                if name is None:
                    continue
                index, p = next((i, p) for i, p in enumerate(self._arg_params) if p.name == name)
                default = None if p.default is inspect.Parameter.empty else p.default
                slots.append((index, axis, default))
        return sorted(slots)

    def shifted(self, args: Sequence[Any], dx: float, dy: float) -> List[Any]:
        """*args* with each declared position moved by the origin (dx, dy).

        A whole-number parameter moves by the origin rounded to a pixel, a float
        one by the exact origin. A position the call leaves out moves from its
        default, one that is ``None`` stays unset, and text that is not a number
        is left for the command to reject.
        """
        out = list(args)
        if dx == 0 and dy == 0:
            return out
        types = {name: tname for name, tname, _ in self.params}
        names = [p.name for p in self._arg_params]
        for index, axis, default in self.point_slots():
            if index == len(out) and default is not None:
                out.append(default)
            if index >= len(out):
                continue
            number = as_number(out[index])
            if number is None:
                continue
            offset = (dx, dy)[axis]
            out[index] = number + (whole_pixels(offset) if types[names[index]] == "int" else offset)
        return out

    def has_position(self, args: Sequence[Any]) -> bool:
        """Whether the call sets any declared position (an omitted one counts at its default)."""
        for index, _axis, default in self.point_slots():
            value = args[index] if index < len(args) else default
            if value is not None:
                return True
        return False

    def turned(self, args: Sequence[Any], frame: Frame) -> List[Any]:
        """*args* with every declared (x, y) pair taken from the frame's coordinates to the image's.

        Whole-number parameters take the turned position rounded to a pixel. A
        pair left unset stays unset; one with a single axis, or with only one
        of its two values set, cannot be turned and is an error. Text that is
        not a number is left for the command to reject.
        """
        out = list(args)
        types = {name: tname for name, tname, _ in self.params}
        names = [p.name for p in self._arg_params]
        defaults = {index: default for index, _axis, default in self.point_slots()}
        for pair in self.points or ():
            if None in pair:
                axis = next(name for name in pair if name)
                raise ValueError(f"'{axis}' is a position with one axis, which has no meaning in a "
                                 "rotated frame")
            indexes = [names.index(name) for name in pair]
            values = [out[i] if i < len(out) else defaults.get(i) for i in indexes]
            if all(v is None for v in values):
                continue
            if any(v is None for v in values):
                raise ValueError(f"{pair[0]} and {pair[1]} are positions in a rotated frame, so it "
                                 f"needs both {pair[0]} and {pair[1]}")
            numbers = [as_number(v) for v in values]
            if None in numbers:
                continue
            turned = frame.to_image(*numbers)
            for name, number, value in zip(pair, numbers, turned):
                if types[name] == "int" and not math.isfinite(value):
                    bad = number if not math.isfinite(number) else value
                    raise ValueError(f"parameter '{name}' is {bad}, not a position that can be turned "
                                     "in a rotated frame")
            for index, name, value in zip(indexes, pair, turned):
                if index > len(out):
                    raise ValueError(f"give {pair[0]} and {pair[1]} together")
                if index == len(out):
                    out.append(None)
                out[index] = whole_pixels(value) if types[name] == "int" else value
        return out

    @property
    def undeclared_points(self) -> List[str]:
        """Parameters named like a position that ``points=`` does not cover."""
        if self.points is not None:
            return []
        return [p.name for p in self._arg_params if p.name in POSITION_PARAM_NAMES]

    @property
    def undeclared_paths(self) -> List[str]:
        """Parameters named like a path that ``paths=`` does not cover."""
        return [p.name for p in self._arg_params
                if p.name in PATH_PARAM_NAMES and p.name not in self.paths]

    @property
    def slots(self) -> List[ParamSlot]:
        """The parameters a call can name: every one but a variadic tail."""
        return [ParamSlot(p.name, p.default is inspect.Parameter.empty,
                          None if p.default is inspect.Parameter.empty else p.default)
                for p in self._arg_params if p.kind is not p.VAR_POSITIONAL]

    @property
    def usage(self) -> str:
        """Clean usage string, e.g. ``THRESHOLD <value:int> [mode:str=binary]``."""
        if self.signature is None:
            return _doc_syntax(self.doc, self.name)
        parts = [self.name]
        for p in self._arg_params:
            tname = _type_name(p.annotation)
            label = f"{p.name}:{tname}" if tname else p.name
            if p.kind == p.VAR_POSITIONAL:
                parts.append(f"[{label}...]")
            elif p.default is inspect.Parameter.empty:
                parts.append(f"<{label}>")
            elif p.default is None:
                parts.append(f"[{label}]")
            else:
                parts.append(f"[{label}={p.default}]")
        return " ".join(parts)

    @property
    def summary(self) -> str:
        """Short description: the docstring part after ' — ' (or the whole line)."""
        for sep in (" — ", " - "):
            if sep in self.doc:
                return self.doc.split(sep, 1)[1].strip()
        return self.doc

    @property
    def arity(self) -> Tuple[int, Optional[int]]:
        """(min_args, max_args or None for variadic)."""
        lo, hi = 0, 0
        for p in self._arg_params:
            if p.kind == p.VAR_POSITIONAL:
                return lo, None
            hi += 1
            if p.default is inspect.Parameter.empty:
                lo += 1
        return lo, hi


class CommandRegistry:
    BUILTIN_SOURCE = "builtin"

    def __init__(self):
        self._commands: Dict[str, CommandInfo] = {}
        self._origin_stack: List[str] = []

    def register(self, name: str, *, source: str = "builtin", allow_override: bool = False,
                 category: Optional[str] = None, paths: Optional[Dict[str, str]] = None,
                 geometry: str = CHANGES_GEOMETRY, defines: Sequence[str] = (),
                 buffers: Sequence[str] = (),
                 points: Optional[Sequence[Sequence[Optional[str]]]] = None,
                 choices: Optional[Mapping[str, Sequence[str]]] = None,
                 rotation: Optional[str] = None,
                 extensions: Optional[Sequence[str]] = None):
        """Decorator factory — @registry.register('CMD', source='my_plugin')

        ``paths`` maps parameter names to how the command uses them
        (``read``, ``write``, ``glob`` or ``template``). Embedders that
        restrict file access rely on it.

        ``extensions`` lists the file types (``(".bin", ".raw")``) a ``write`` or
        ``template`` path of the command may name when an embedder such as the editor
        confines the run; the default is the picture formats, so a command that writes
        anything else must say so. The executor refuses other types there, because a file
        the run plants (a script, ``pixlang.toml``) is run by the tools around the editor.
        A developer's own ``pixlang run`` is not restricted.

        ``geometry`` says whether output pixels stay at the coordinates of the
        input pixels (``"preserves"``: filters, colour and depth changes,
        drawing) or move (``"changes"``: resize, crop, rotate, ...). After a
        changing command the metadata that holds coordinates (contours, components,
        labels) is dropped. The default is ``"changes"``: a command that forgets
        to declare costs a re-run of FIND_CONTOURS, while the opposite default
        would silently report coordinates that no longer match the image.

        ``defines`` and ``buffers`` name the variables and buffer slots the
        command writes into the context, so the linter and the editor know them
        before the pipeline runs. A name may contain ``{param}``, replaced by the
        argument of that parameter (``STATS`` writes ``{prefix}_mean``).

        ``points`` lists the parameters that are image positions as (x, y) name
        pairs, ``(("x", "y"),)``; ``("x", None)`` is a position with one axis.
        Inside a FRAME block the executor moves them by the frame origin. A
        command with parameters named like positions (``x``, ``y1``, ...) must
        declare them, or ``points=()`` when they are something else.

        ``rotation`` says how the command follows a FRAME with an angle. A
        rotated frame turns a rectangle, which a command that cuts or searches an
        axis-aligned region cannot use, so the default is that the command is
        refused there (when it has a position to move). ``"points"`` lets the
        executor turn every declared (x, y) pair, right for commands whose
        positions are independent points (a line, a text anchor). ``"frame"``
        leaves the arguments as written and puts the active
        :class:`~pixlang.commands.frames.Frame` into the context under
        ``FRAME_KEY`` for the command to apply itself, for a command that scans
        along the turned axes.

        ``choices`` maps a text parameter to the closed set of words it
        accepts (``{"direction": ("h", "v")}``). A bare word in that position is
        that word even when a variable of the same name exists; ``$name`` still
        reads the variable.
        """
        if geometry not in GEOMETRY_MODES:
            raise ValueError(f"[PixLang Registry] {name}: geometry must be one of "
                             f"{', '.join(GEOMETRY_MODES)}, got {geometry!r}")
        written_ext = _check_extensions(name, extensions, paths or {})
        if rotation is not None and rotation not in ROTATION_MODES:
            raise ValueError(f"[PixLang Registry] {name}: rotation must be one of "
                             f"{', '.join(ROTATION_MODES)}, got {rotation!r}")

        def decorator(fn: Callable) -> Callable:
            key = name.upper()
            existing = self._commands.get(key)
            if existing is not None and not allow_override:
                raise ConflictError(
                    f"[PixLang Registry] Command '{key}' is already registered "
                    f"by '{existing.source}'. Pass allow_override=True to shadow it."
                )
            doc = (fn.__doc__ or "").strip().splitlines()[0].strip() if fn.__doc__ else ""
            try:
                sig = inspect.signature(fn)
            except (TypeError, ValueError):
                sig = None
            accepts_ctx = sig is not None and "_ctx" in sig.parameters
            declared = _check_paths(key, sig, paths or {})
            written = _check_names(key, sig, "defines", defines)
            slots = _check_names(key, sig, "buffers", buffers)
            positions = _check_points(key, sig, points)
            words = _check_choices(key, sig, choices or {})
            origin = self._origin_stack[-1] if self._origin_stack else source
            cat = category or ("Plugin" if source != self.BUILTIN_SOURCE else "")
            self._commands[key] = CommandInfo(
                name=key, fn=fn, source=source, doc=doc,
                accepts_ctx=accepts_ctx, signature=sig,
                category=cat, origin=origin, shadowed=existing, paths=declared,
                geometry=geometry, defines=written, buffers=slots,
                points=positions, choices=words, rotation=rotation, extensions=written_ext,
            )
            return fn
        return decorator

    @contextlib.contextmanager
    def origin(self, tag: str) -> Iterator[None]:
        """Attribute every registration inside the block to loader origin *tag*."""
        self._origin_stack.append(tag)
        try:
            yield
        finally:
            self._origin_stack.pop()

    def copy(self) -> CommandRegistry:
        """Independent registry with the same commands.

        Each entry is copied, with its source, origin and shadow chain, so
        later registrations, ``unregister_source`` and ``set_category`` on the
        copy never touch this registry. The copy has no active ``origin`` block.
        """
        clone = type(self)()
        clone._commands = {key: _copy.copy(info) for key, info in self._commands.items()}
        return clone

    def unregister(self, name: str) -> bool:
        """Remove one command; a command it shadowed (allow_override) is restored."""
        key = name.upper()
        info = self._commands.pop(key, None)
        if info is None:
            return False
        if info.shadowed is not None:
            self._commands[key] = info.shadowed
        return True

    def unregister_source(self, source: str) -> List[str]:
        """Remove every command whose ``source`` or ``origin`` equals *source*.

        Returns the removed command names. Used by the plugin loader to roll
        back a partially failed registration and to reload a changed plugin.
        """
        removed = []
        for key in list(self._commands):
            info = self._commands.get(key)
            while info is not None and source in (info.source, info.origin):
                self.unregister(key)
                removed.append(key)
                info = self._commands.get(key)
        return sorted(set(removed))

    def _unknown(self, key: str) -> UnknownCommandError:
        suggestions = self._suggestions(key)
        hint = f"  Did you mean: {', '.join(suggestions)}?" if suggestions else ""
        return UnknownCommandError(
            f"Unknown command: '{key}'.{hint}\n"
            f"  Run 'pixlang commands' to list all {len(self._commands)} commands.",
            name=key, suggestions=suggestions,
        )

    def get(self, name: str) -> Callable:
        key = name.upper()
        if key not in self._commands:
            raise self._unknown(key)
        return self._commands[key].fn

    def get_info(self, name: str) -> CommandInfo:
        key = name.upper()
        if key not in self._commands:
            raise self._unknown(key)
        return self._commands[key]

    def bind(self, name: str, args: Sequence[Any],
             named: Optional[Mapping[str, Any]] = None) -> List[Any]:
        """The positional argument list of a call that also names some of its arguments."""
        info = self.get_info(name)
        return bind_arguments(info.name, info.slots, args, named or {}, info.usage)

    def invoke(self, name: str, image: Any, args: List[Any], ctx: Optional[Dict[str, Any]] = None,
               named: Optional[Mapping[str, Any]] = None) -> Any:
        """Run command *name* on *image* with already-resolved arguments.

        Single entry point used by the executor:
          1. looks the command up (UnknownCommandError with suggestions),
          2. places the ``named`` arguments among the positional ones,
          3. checks the argument count against the signature (usage on error),
          4. coerces args to the annotated types (int/float/str/bool),
          5. passes ``_ctx`` only to commands that declare it,
          6. re-attaches the input's metadata if the command returned a bare
             array (unless the command is marked ``fresh_image``),
          7. drops the carried-over geometric metadata when the command changes
             geometry or the output has a different size.
        """
        info = self.get_info(name)
        args = self.bind(name, args, named)
        lo, hi = info.arity
        if len(args) < lo or (hi is not None and len(args) > hi):
            want = f"{lo}" if lo == hi else (f"at least {lo}" if hi is None else f"{lo}-{hi}")
            raise ArgumentError(
                f"[{info.name}] expects {want} argument(s), got {len(args)}.\n"
                f"  Usage: {info.usage}"
            )
        args = _coerce_args(info, args)
        if info.accepts_ctx:
            result = info.fn(image, *args, _ctx=ctx if ctx is not None else {})
        else:
            result = info.fn(image, *args)
        return _settle_geometry(info, image, _carry_meta(info.fn, image, result))

    def list_commands(self) -> List[str]:
        return sorted(self._commands.keys())

    def list_info(self) -> List[CommandInfo]:
        return [self._commands[k] for k in sorted(self._commands)]

    def commands_by_source(self) -> Dict[str, List[CommandInfo]]:
        groups: Dict[str, List[CommandInfo]] = {}
        for info in self._commands.values():
            groups.setdefault(info.source, []).append(info)
        return dict(sorted(groups.items()))

    def __len__(self) -> int:
        return len(self._commands)

    def __contains__(self, name: str) -> bool:
        return name.upper() in self._commands

    def _suggestions(self, key: str, max_n: int = 3) -> List[str]:
        """Close-match typo suggestions (difflib), falling back to prefix match."""
        names = list(self._commands)
        found = difflib.get_close_matches(key, names, n=max_n, cutoff=0.6)
        if not found and len(key) >= 3:
            found = [k for k in sorted(names) if k.startswith(key[:3])][:max_n]
        return found


class ConflictError(Exception):
    """Raised when two sources try to register the same command name."""


class UnknownCommandError(NameError):
    """Raised for a command name that is not registered."""

    def __init__(self, message: str = "", name: str = "", suggestions: Optional[List[str]] = None):
        super().__init__(f"[PixLang] {message}")
        self.message = message      # without the "[PixLang]" prefix, for callers that add their own
        self.command = name
        self.suggestions = list(suggestions or [])


def _type_name(ann: Any) -> str:
    if ann is inspect.Parameter.empty:
        return ""
    if ann in _TYPE_NAMES:
        return _TYPE_NAMES[ann]
    if isinstance(ann, str):          # postponed annotations in plugin files
        return ann.strip().strip("'\"")
    return getattr(ann, "__name__", str(ann))


def _check_paths(name: str, sig: Optional[inspect.Signature],
                 paths: Dict[str, str]) -> Dict[str, str]:
    for pname, mode in paths.items():
        if mode not in PATH_MODES:
            raise ValueError(f"[PixLang Registry] {name}: path mode for '{pname}' must be one of "
                             f"{', '.join(PATH_MODES)}, got {mode!r}")
        param = sig.parameters.get(pname) if sig is not None else None
        if param is None:
            raise ValueError(f"[PixLang Registry] {name} has no parameter '{pname}' to mark as a path")
        if param.kind is param.VAR_POSITIONAL:
            raise ValueError(f"[PixLang Registry] {name}: variadic parameter '{pname}' "
                             "cannot be a path")
    return dict(paths)


def _check_extensions(cmd: str, extensions: Optional[Sequence[str]],
                      paths: Dict[str, str]) -> Optional[Tuple[str, ...]]:
    if extensions is None:
        return None
    if isinstance(extensions, str):
        raise ValueError(f"[PixLang Registry] {cmd}: extensions must be a sequence, "
                         f"got the string {extensions!r}")
    if not set(paths.values()) & {"write", "template"}:
        raise ValueError(f"[PixLang Registry] {cmd}: extensions only apply to a command with a "
                         "write or template path")
    listed = tuple(extensions)
    for ext in listed:
        if not ext.startswith(".") or ext != ext.lower() or len(ext) < 2:
            raise ValueError(f"[PixLang Registry] {cmd}: extension {ext!r} must be lower case "
                             "and start with a dot, like '.png'")
    if not listed:
        raise ValueError(f"[PixLang Registry] {cmd}: extensions is empty")
    return listed


def _check_points(cmd: str, sig: Optional[inspect.Signature],
                  points: Optional[Sequence[Sequence[Optional[str]]]]) -> Optional[Tuple[Point, ...]]:
    if points is None:
        return None
    if isinstance(points, str):
        raise ValueError(f"[PixLang Registry] {cmd}: points must be a sequence of pairs, "
                         f"got the string {points!r}")
    seen = set()
    pairs = []
    for pair in points:
        if isinstance(pair, str) or len(pair) != 2:
            raise ValueError(f"[PixLang Registry] {cmd}: points must be pairs of parameter "
                             f"names (x, y), got {pair!r}")
        if pair[0] is None and pair[1] is None:
            raise ValueError(f"[PixLang Registry] {cmd}: the position {pair!r} names no parameter")
        for name in pair:
            if name is None:
                continue
            param = sig.parameters.get(name) if sig is not None else None
            if param is None:
                raise ValueError(f"[PixLang Registry] {cmd} has no parameter '{name}' to mark "
                                 "as a position")
            if param.kind is param.VAR_POSITIONAL:
                raise ValueError(f"[PixLang Registry] {cmd}: variadic parameter '{name}' "
                                 "cannot be a position")
            kind = _type_name(param.annotation)
            if kind not in ("", "int", "float"):
                raise ValueError(f"[PixLang Registry] {cmd}: position parameter '{name}' must be "
                                 f"a number (int or float), got {kind}")
            if name in seen:
                raise ValueError(f"[PixLang Registry] {cmd}: '{name}' is declared twice in points")
            seen.add(name)
        pairs.append((pair[0], pair[1]))
    return tuple(pairs)


def _check_choices(cmd: str, sig: Optional[inspect.Signature],
                   choices: Mapping[str, Sequence[str]]) -> Dict[str, Tuple[str, ...]]:
    declared: Dict[str, Tuple[str, ...]] = {}
    for pname, words in choices.items():
        param = sig.parameters.get(pname) if sig is not None else None
        if param is None or pname in _SKIP_PARAMS:
            raise ValueError(f"[PixLang Registry] {cmd} has no parameter '{pname}' to give choices")
        if param.kind is param.VAR_POSITIONAL:
            raise ValueError(f"[PixLang Registry] {cmd}: variadic parameter '{pname}' "
                             "cannot have choices")
        kind = _type_name(param.annotation)
        if kind not in ("", "str"):
            raise ValueError(f"[PixLang Registry] {cmd}: choices belong to a text parameter, "
                             f"'{pname}' is {kind}")
        if isinstance(words, str) or not words or not all(isinstance(w, str) and w for w in words):
            raise ValueError(f"[PixLang Registry] {cmd}: choices for '{pname}' must be a "
                             f"non-empty sequence of words, got {words!r}")
        declared[pname] = tuple(dict.fromkeys(words))
    return declared


def _check_names(cmd: str, sig: Optional[inspect.Signature], what: str,
                 names: Sequence[str]) -> Tuple[str, ...]:
    if isinstance(names, str):
        raise ValueError(f"[PixLang Registry] {cmd}: {what} must be a sequence of names, "
                         f"got the string {names!r}")
    params = set(sig.parameters) - set(_SKIP_PARAMS) if sig is not None else set()
    for name in names:
        for placeholder in _PLACEHOLDER.findall(name):
            if placeholder not in params:
                raise ValueError(f"[PixLang Registry] {cmd}: {what} entry {name!r} names "
                                 f"no parameter '{placeholder}'")
        if not _NAME.fullmatch(_PLACEHOLDER.sub("x", name)):
            raise ValueError(f"[PixLang Registry] {cmd}: {what} entry {name!r} is not a valid name")
    return tuple(names)


def _doc_syntax(doc: str, name: str) -> str:
    for sep in (" — ", "  - "):
        if sep in doc:
            return doc.split(sep, 1)[0].strip()
    return doc.strip() or name


def _coerce_args(info: CommandInfo, args: List[Any]) -> List[Any]:
    params = info._arg_params
    out = []
    for i, value in enumerate(args):
        if i < len(params):
            p = params[i]
        elif params and params[-1].kind == params[-1].VAR_POSITIONAL:
            p = params[-1]
        else:
            out.append(value)
            continue
        out.append(_coerce(info.name, p.name, _type_name(p.annotation), value))
    return out


def _coerce(cmd: str, pname: str, tname: str, value: Any) -> Any:
    if value is None or tname not in ("int", "float", "str", "bool"):
        return value

    def fail(extra: str = "") -> ArgumentError:
        return ArgumentError(
            f"[{cmd}] parameter '{pname}' expects {tname}, got {value!r}{extra}"
        )

    if tname == "str":
        if isinstance(value, bool):
            return "true" if value else "false"    # the word the user wrote, not Python's repr
        return value if isinstance(value, str) else str(value)
    if tname == "bool":
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)) and value in (0, 1):
            return bool(value)
        s = str(value).strip().lower()
        if s in _TRUE:
            return True
        if s in _FALSE:
            return False
        raise fail(" (use true/false)")
    if isinstance(value, bool):
        raise fail()
    if tname == "float":
        try:
            number = float(value) if isinstance(value, (int, float)) else float(str(value).strip())
        except ValueError:
            raise fail() from None
        # a NaN from a missing measurement would otherwise flow into the filter and blank the image
        if not math.isfinite(number):
            raise fail(" (a finite number is needed; a missing measurement is NaN, test it first)")
        return number
    # int
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if value.is_integer():
            return int(value)
        raise fail(" (not a whole number)")
    s = str(value).strip()
    try:
        return int(s)
    except ValueError:
        pass
    try:
        f = float(s)
    except ValueError:
        raise fail() from None
    if f.is_integer():
        return int(f)
    raise fail(" (not a whole number)")


def _carry_meta(fn: Callable, image: Any, result: Any) -> Any:
    """If *image* carried metadata and *result* is a bare array, re-wrap it."""
    if getattr(fn, "fresh_image", False):
        return result
    if not isinstance(image, dict) or isinstance(result, dict) or result is None:
        return result
    if not hasattr(result, "shape"):
        return result
    wrapped = {k: v for k, v in image.items() if k != "_image"}
    wrapped["_image"] = result
    return wrapped


def _settle_geometry(info: CommandInfo, image: Any, result: Any) -> Any:
    if not isinstance(image, dict) or not isinstance(result, dict):
        return result
    moved = info.geometry == CHANGES_GEOMETRY or _size(result) != _size(image)
    if not moved:
        return result
    # identity check: metadata the command attached for its own output stays
    stale = [k for k in GEOMETRIC_META_KEYS
             if k in result and k in image and result[k] is image[k]]
    if not stale:
        return result
    return {k: v for k, v in result.items() if k not in stale}


def translate_geometry(meta: dict, dx: int, dy: int) -> dict:
    """Copy of *meta* with contours, components and detections moved by (dx, dy) and the label image dropped.

    For metadata computed on a sub-region of an image, to express it in the
    coordinates of the whole image.
    """
    out = {k: v for k, v in meta.items() if k not in UNTRANSLATABLE_META_KEYS}
    if "contours" in out:
        out["contours"] = [c + np.array([dx, dy], dtype=c.dtype) for c in out["contours"]]
    if "components" in out:
        out["components"] = [
            {**c, "x": c["x"] + dx, "y": c["y"] + dy, "cx": c["cx"] + dx, "cy": c["cy"] + dy}
            for c in out["components"]]
    if "detections" in out:
        out["detections"] = [
            {**d, "bbox": [d["bbox"][0] + dx, d["bbox"][1] + dy, *d["bbox"][2:]]}
            for d in out["detections"]]
    return out


def _size(wrapped: dict) -> Optional[Tuple[int, ...]]:
    pixels = wrapped.get("_image")
    return pixels.shape[:2] if hasattr(pixels, "shape") else None
