"""Keep an embedder's file access inside a few directories.

Commands declare which of their parameters are paths (``paths=`` on
``CommandRegistry.register``). An embedder such as the web editor gives its
executor a :class:`PathGuard`; the executor then runs every declared path
through it before the command sees the value.
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path, PureWindowsPath
from typing import Iterable, List, Optional, Sequence, Union

# Parameters with these names must be declared, whether or not the command is
# a built-in: it is how a new INFER-style command cannot slip past the guard.
PATH_PARAM_NAMES = frozenset({
    "path", "file", "filename", "template", "pattern", "model", "labels",
    "dir", "directory", "folder",
})

# read/write: one file; glob: a pattern matched against the disk;
# template: an output path built at run time from variables
PATH_MODES = ("read", "write", "glob", "template")

_GLOB_CHARS = "*?["

# Names Windows opens as devices, with or without an extension ("con.png" is the console)
WINDOWS_DEVICE_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"}
    | {f"{kind}{n}" for kind in ("COM", "LPT") for n in "123456789\u00b9\u00b2\u00b3"})

_TEMPLATE_FIELD = re.compile(r"\{[^{}]*\}")

# What an embedded run may write unless the command declares more (``extensions=`` on
# ``register``): pictures only, so a plugin's new writer is safe before anyone thinks of it.
DEFAULT_WRITE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")

# Files the tools around the editor run or trust even though their extension is one a command
# may write (CMake executes CMakeLists.txt, pip installs what requirements.txt names)
NEVER_WRITTEN_NAMES = frozenset({"cmakelists.txt", "requirements.txt", "constraints.txt",
                                 "pixlang.toml"})


class PathConfinementError(PermissionError):
    """A path leaves the allowed directories or is not an ordinary file."""


def is_utf8_path(path: Union[str, os.PathLike[str]]) -> bool:
    """Whether the file name survives a round trip through UTF-8.

    A name with a stray byte reaches Python as a lone surrogate, and no tool
    downstream (reports, JSON, the browser) can carry it faithfully.
    """
    try:
        os.fsencode(path).decode("utf-8")
    except UnicodeError:
        return False
    return True


def _on_windows() -> bool:
    return sys.platform == "win32"


def windows_path_problem(text: str, *, network_allowed: bool = False) -> Optional[str]:
    """Why Windows would read *text* as more than a file in a folder, or ``None``.

    This looks at the text as written, because the dangerous cases act before any check on the
    resolved path can: resolving ``\\\\server\\share`` already contacts the server (and offers it
    the user's credentials), and ``con.png`` or ``COM1`` opens a device. *network_allowed*
    lets a two-slash path through, for one that lies in a folder the embedder itself chose.
    """
    if not network_allowed and text.replace("/", "\\").startswith("\\\\"):
        return "network and device paths (starting with two slashes) are not allowed"
    parsed = PureWindowsPath(text)
    names = parsed.parts[1:] if parsed.drive or parsed.root else parsed.parts
    for name in names:
        if ":" in name:
            return f"{name!r} names an alternate data stream"
        if name not in (".", "..") and name != name.rstrip(" ."):
            return f"{name!r} ends in a dot or a space, which Windows drops, so it names another file"
        if name.split(".", 1)[0].rstrip(" ").upper() in WINDOWS_DEVICE_NAMES:
            return f"{name!r} is a reserved device name"
    return None


def refuse_windows_path(text: str, roots: Iterable[Path] = (), *, template: bool = False) -> None:
    """Raise :class:`PathConfinementError` for a path Windows would read as a device, share or stream.

    A path that starts with one of *roots* may be on a network share, because the embedder
    chose that folder (a workspace can live on one).
    """
    if not _on_windows():
        return
    written = PureWindowsPath(text)
    inside = any(written.is_relative_to(PureWindowsPath(str(root))) for root in roots)
    problem = windows_path_problem(_TEMPLATE_FIELD.sub("x", text) if template else text,
                                   network_allowed=inside)
    if problem:
        raise PathConfinementError(f"path {text!r} is not allowed on Windows: {problem}")


def confine(path: Union[str, os.PathLike[str]], roots: Iterable[Path], mode: str = "read",
            *, base: Optional[Path] = None, area: str = "the allowed directories") -> Path:
    """Resolve *path* (symlinks included) and make sure it lies under one of *roots*.

    ``mode`` is ``"read"``, ``"write"`` or ``"dir"``. Existing targets of read
    and write must be regular files, which keeps FIFOs, devices and ``/proc``
    entries from blocking or leaking. A missing read target is returned as is:
    the command reports it in its own words.
    """
    text = os.fspath(path)
    if "\0" in text:
        raise PathConfinementError(f"path {text!r} contains a NUL byte")
    if not is_utf8_path(text):
        raise PathConfinementError(f"path {text!r} is not valid UTF-8; rename the file")
    roots = list(roots)
    refuse_windows_path(text, roots)
    candidate = Path(text)
    if base is not None and not candidate.is_absolute():
        candidate = Path(base) / candidate
    try:
        resolved = candidate.resolve()
        allowed = [Path(r).resolve() for r in roots]
    except (OSError, RuntimeError) as exc:
        raise PathConfinementError(f"path {text!r} cannot be resolved ({exc})") from None
    if not any(resolved.is_relative_to(r) for r in allowed):
        raise PathConfinementError(f"path {text!r} is outside {area}")
    if mode != "dir" and resolved.exists() and not resolved.is_file():
        raise PathConfinementError(f"path {text!r} is not a regular file")
    return resolved


def is_within(path: Union[str, os.PathLike[str]], root: Path) -> bool:
    """Whether *path*, with symlinks resolved, lies under *root*."""
    return Path(path).resolve().is_relative_to(Path(root).resolve())


class PathGuard:
    """The directories an embedded run may use, and where relative paths start.

    Relative reads start in ``base_dir`` and fall back to ``fallback_dir``;
    relative writes start in ``write_base`` (default ``base_dir``).
    """

    def __init__(self, base_dir: Path, read_roots: Iterable[Path], write_roots: Iterable[Path],
                 *, write_base: Optional[Path] = None, fallback_dir: Optional[Path] = None,
                 area: str = "the editor workspace") -> None:
        self.base_dir = Path(base_dir)
        self.read_roots: List[Path] = [Path(r) for r in read_roots]
        self.write_roots: List[Path] = [Path(r) for r in write_roots]
        self.write_base = Path(write_base) if write_base is not None else self.base_dir
        self.fallback_dir = Path(fallback_dir) if fallback_dir is not None else None
        self.area = area

    def resolve(self, value: str, mode: str,
                extensions: Sequence[str] = DEFAULT_WRITE_EXTENSIONS) -> str:
        """The confined form of a declared path argument, ready for the command.

        *extensions* are the file types the command may write; only write and template
        paths use them.
        """
        refuse_windows_path(value, self.read_roots + self.write_roots, template=mode == "template")
        if mode == "write":
            resolved = confine(value, self.write_roots, "write",
                               base=self.write_base, area=self.area)
            self._check_written(value, resolved, extensions)
            return str(resolved)
        if mode == "read":
            return str(confine(self._read_start(value), self.read_roots, "read",
                               base=self.base_dir, area=self.area))
        if mode == "glob":
            return self._glob(value)
        if mode == "template":
            self._template(value, extensions)
            return value
        raise ValueError(f"unknown path mode {mode!r}")

    def allows(self, path: Path, mode: str = "read") -> bool:
        roots = self.write_roots if mode == "write" else self.read_roots
        try:
            confine(path, roots, mode, area=self.area)
        except PathConfinementError:
            return False
        return True

    def check_module(self, path: Path) -> Path:
        """Gate for IMPORT / INCLUDE targets: a ``.pxl`` file inside the read roots."""
        resolved = confine(path, self.read_roots, "read", area=self.area)
        if resolved.suffix.lower() != ".pxl":
            raise PathConfinementError(f"path {str(path)!r} is not a .pxl file")
        return resolved

    def _read_start(self, value: str) -> str:
        if self.fallback_dir is not None and not Path(value).is_absolute() \
                and not (self.base_dir / value).exists() and (self.fallback_dir / value).exists():
            return str(self.fallback_dir / value)
        return value

    def _glob(self, pattern: str) -> str:
        if pattern.startswith("~") or ".." in Path(pattern).parts:
            raise PathConfinementError(f"path {pattern!r} is outside {self.area}")
        full = pattern if Path(pattern).is_absolute() else str(self.base_dir / pattern)
        cut = min((i for i in (full.find(c) for c in _GLOB_CHARS) if i >= 0), default=len(full))
        confine(os.path.dirname(full[:cut]) or ".", self.read_roots, "dir", area=self.area)
        return full

    def _check_written(self, value: str, resolved: Path, extensions: Sequence[str]) -> None:
        """Refuse a write to a hidden folder or file, or to a type the command does not produce.

        Both spellings are checked: the resolved target (a symlink named ``a.png`` that leads to
        ``pixlang.toml``) and, for a relative path, the name as written (a symlinked folder
        must not make ``.git`` look like ``g``). Names are compared in lower case because
        Windows and macOS see ``PIXLANG.TOML`` as ``pixlang.toml``.
        """
        roots = [Path(r).resolve() for r in self.write_roots]
        home = next((r for r in roots if resolved.is_relative_to(r)), None)
        parts = list(resolved.relative_to(home).parts) if home is not None else [resolved.name]
        written = Path(value)
        if not written.is_absolute():
            parts += [p for p in written.parts if p not in (".", "..")]
        self._refuse_hidden(value, parts)
        for name in {resolved.name, written.name}:
            self._refuse_type(value, name, extensions)

    def _refuse_hidden(self, value: str, parts: Sequence[str]) -> None:
        for part in parts:
            if part.startswith("."):
                raise PathConfinementError(
                    f"path {value!r} is refused in {self.area}: {part!r} starts with a dot, and "
                    f"dot folders and files (.git, .vscode, .env) configure tools that run "
                    f"code. Write to a visible name, or run the pipeline with `pixlang run`")

    def _refuse_type(self, value: str, name: str, extensions: Sequence[str]) -> None:
        lowered = name.lower()
        suffix = os.path.splitext(lowered)[1]
        if lowered in NEVER_WRITTEN_NAMES or suffix not in extensions:
            raise PathConfinementError(
                f"path {value!r} is refused in {self.area}: this command writes "
                f"{', '.join(extensions)} files only, because other types (pixlang.toml, "
                f"*.py, *.pxl, scripts, configuration) are run or trusted by the tools around "
                f"the editor. Use one of those extensions, or run the pipeline with `pixlang run`")

    def _template(self, template: str, extensions: Sequence[str]) -> None:
        literal = template.split("{", 1)[0]
        if ".." in Path(template).parts:
            raise PathConfinementError(f"path {template!r} is outside {self.area}")
        self._check_template_name(template, extensions)
        if Path(literal).is_absolute():
            confine(os.path.dirname(literal), self.write_roots, "dir", area=self.area)

    def _check_template_name(self, template: str, extensions: Sequence[str]) -> None:
        """The literal parts of a template; what a field becomes is checked once it is rendered."""
        marked = _TEMPLATE_FIELD.sub("\0", template)
        parts = [p for p in re.split(r"[\\/]", marked) if p]
        self._refuse_hidden(template, [p.replace("\0", "x") for p in parts
                                       if p.startswith(".")])
        last = parts[-1] if parts else ""
        dot = last.rfind(".")
        if dot >= 0 and "\0" not in last[dot:]:
            self._refuse_type(template, last.replace("\0", "x"), extensions)
        elif dot < 0 and "\0" not in last:
            self._refuse_type(template, last, extensions)
