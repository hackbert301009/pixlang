"""Output path templates (``{stem}``, ``{parent}``, ...) shared by SAVE_EACH and the report writers."""
from __future__ import annotations

import hashlib
import os
import re
import string
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

MAX_FORMAT_FIELD = 1000            # largest width or precision a format spec may ask for
MAX_TEMPLATE_CHARS = 64 * 1024     # longest text a template or message may produce
HASH_HEX_DIGITS = 8
PATH_SEPARATOR_REPLACEMENT = "__"
INPUT_FIELDS = ("name", "stem", "ext", "dir", "parent", "path", "hash", "index", "index1")


class TemplateError(ValueError):
    """A template that cannot be filled in, or two inputs that would share one output."""


def common_base(paths: Iterable[Any]) -> Path:
    """The deepest directory that holds every one of *paths* (the glob base of a batch)."""
    absolute = [os.path.abspath(str(p)) for p in paths]
    if not absolute:
        return Path(".").resolve()
    if len(absolute) == 1:
        return Path(absolute[0]).parent
    try:
        return Path(os.path.commonpath([os.path.dirname(p) for p in absolute]))
    except ValueError:                      # different drives
        return Path(absolute[0]).parent


def input_fields(path: Any, index: int, base: Optional[Path] = None) -> Dict[str, Any]:
    """The template fields of one input file.

    ``path`` is the file below *base* with the separators written as ``__``,
    ``hash`` the first digits of the SHA-256 of its resolved path: both stay
    different for two files that share a name.
    """
    source = Path(str(path))
    absolute = Path(os.path.abspath(str(source)))
    try:
        below = absolute.relative_to(base) if base is not None else Path(absolute.name)
    except ValueError:
        below = Path(absolute.name)
    resolved = str(source.resolve())
    return {
        "name": source.stem, "stem": source.stem, "ext": source.suffix,
        "dir": str(source.parent), "parent": absolute.parent.name,
        "path": PATH_SEPARATOR_REPLACEMENT.join(below.parts),
        "hash": hashlib.sha256(resolved.encode("utf-8")).hexdigest()[:HASH_HEX_DIGITS],
        "index": index, "index1": index + 1,
    }


_SPEC_NUMBERS = re.compile(r"(?:[^{}]?[<>=^])?[-+ ]?z?#?0?(\d*)[,_]?(?:\.(\d*))?")
_PLAIN_FIELD = re.compile(r"\w+")


def check_format_spec(spec: str) -> None:
    """Refuse a width or precision that would build an enormous string."""
    match = _SPEC_NUMBERS.match(spec)
    for kind, digits in zip(("width", "precision"), match.groups() if match else ()):
        if digits and int(digits) > MAX_FORMAT_FIELD:
            raise TemplateError(f"format {kind} {digits} is above the limit of {MAX_FORMAT_FIELD}")


def check_length(text: str) -> str:
    if len(text) > MAX_TEMPLATE_CHARS:
        raise TemplateError(f"the text is {len(text):,} characters long, above the limit "
                            f"of {MAX_TEMPLATE_CHARS:,}")
    return text


class _SafeFormatter(string.Formatter):
    """``str.format`` without attribute or index access and with bounded width, precision and length."""

    def get_field(self, field_name: str, args: Sequence[Any], kwargs: Mapping[str, Any]):
        if not _PLAIN_FIELD.fullmatch(field_name):
            raise TemplateError(f"{{{field_name}}}: attribute and index access are not allowed")
        return super().get_field(field_name, args, kwargs)

    def format_field(self, value: Any, format_spec: str) -> str:
        check_format_spec(format_spec)
        return check_length(super().format_field(value, format_spec))


_FORMATTER = _SafeFormatter()


def render_template(template: str, fields: Mapping[str, Any]) -> str:
    try:
        return check_length(_FORMATTER.vformat(template, (), fields))
    except (KeyError, ValueError, IndexError) as exc:
        raise TemplateError(f"Template error in {template!r}: {exc}. "
                            f"Fields: {', '.join(fields)}") from None


def refuse_collisions(targets: Sequence[str], inputs: Sequence[str], template: str,
                      what: str) -> None:
    """Raise when two inputs would be written to the same path.

    Without it the second silently overwrites the first and the batch looks
    complete while results are missing.
    """
    owners: Dict[str, List[str]] = {}
    for target, source in zip(targets, inputs):
        owners.setdefault(os.path.normcase(os.path.normpath(target)), []).append(source)
    clashes = {t: s for t, s in owners.items() if len(s) > 1}
    if not clashes:
        return
    lines = [f"  {target} <- {', '.join(sources)}" for target, sources in clashes.items()]
    raise TemplateError(
        f"{what} template {template!r} gives several inputs the same file; add {{parent}}, "
        f"{{path}} or {{hash}} to keep them apart:\n" + "\n".join(lines))
