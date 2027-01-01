"""Console summary and report files (JSON, CSV, text) for finished runs."""
from __future__ import annotations

import csv
import io
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from pixlang._style import Style
from pixlang.commands.confine import PathGuard
from pixlang.commands.templates import (
    TemplateError,
    common_base,
    input_fields,
    refuse_collisions,
    render_template,
)
from pixlang.display import escape_controls, escape_name, int_text
from pixlang.executor.engine import display_value
from pixlang.executor.profile import format_table, profile_dict
from pixlang.executor.results import Check, Measurement, RunReport, Verdict
from pixlang.parser import PixAssertionError

REPORT_SCHEMA = 1
DURATION_DIGITS = 1
CSV_FIXED_COLUMNS = ("input", "verdict", "checks_evaluated", "failed_checks", "error")
FAILED_CHECK_SEPARATOR = "; "
CSV_FORMULA_STARTS = ("=", "+", "-", "@", "\t", "\r")
NO_CHECKS_WARNING = "warning: no CHECK or ASSERT was evaluated — this PASS proves nothing"
NAN_TEXT = "NaN"
NOT_MEASURED_NOTE = "not measured (NaN)"

_VERDICT_COLOUR = {Verdict.PASS: "green", Verdict.FAIL: "red", Verdict.ERROR: "yellow"}


class ReportError(ValueError):
    """A report target that cannot be used (unknown format, bad template)."""


def plain_style() -> Style:
    style = Style()
    style.enabled = False      # files never get colour, whatever FORCE_COLOR says
    return style


def format_value(value: Any, compared: Sequence[Any] = ()) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if math.isnan(value):
            return NAN_TEXT
        return display_value(value, compared)
    return int_text(value) if isinstance(value, int) else escape_controls(str(value))


def format_operands(check: Check) -> str:
    return ", ".join(format_value(v, check.operands) for v in check.operands)


def report_for(executor, failure: Optional[BaseException], **fields) -> RunReport:
    """The report of a run that ended with *failure* (or none).

    A failed ASSERT is already recorded as a failed check, so it is a FAIL
    verdict and not an error.
    """
    rejected = isinstance(failure, PixAssertionError)
    return executor.report(error=None if rejected else failure, **fields)


def format_summary(report: RunReport, style: Optional[Style] = None) -> str:
    """The lines printed after a run: each result, then the verdict."""
    style = style if style is not None else plain_style()
    names = [r.name for r in report.measurements]
    width = max(map(len, names), default=0)
    lines: List[str] = []
    for result in report.results:
        if isinstance(result, Measurement):
            unit = f" {escape_controls(result.unit)}" if result.unit else ""
            note = ""
            if isinstance(result.value, float) and math.isnan(result.value):
                note = "  " + style.paint(f"! {NOT_MEASURED_NOTE}", "yellow")
            lines.append(f"  {result.name:<{width}}  {format_value(result.value)}{unit}{note}")
        elif result.passed:
            lines.append(f"  {style.paint('✓', 'green')}  {escape_controls(result.text)}")
        else:
            lines.append(f"  {style.paint('✗', 'red')}  {_failure_text(result)}")
    verdict = style.paint(report.verdict.value, _VERDICT_COLOUR[report.verdict], "bold")
    plural = "" if report.checks_evaluated == 1 else "s"
    lines.append(f"  Verdict: {verdict} ({report.checks_evaluated} check{plural})")
    if report.verdict is Verdict.PASS and report.checks_evaluated == 0:
        lines.append("  " + style.paint(NO_CHECKS_WARNING, "yellow"))
    return "\n".join(lines) + "\n"


def _failure_text(check: Check) -> str:
    text = escape_controls(check.text)
    if check.message:
        text += f" — {escape_controls(check.message)}"
    if check.operands:
        text += f"  [{format_operands(check)}]"
    return text


def validate_report_spec(spec: str) -> str:
    """The format name (``json``, ``csv`` or ``txt``) a report path asks for."""
    suffix = Path(spec).suffix.lower()
    if suffix not in _RENDERERS:
        raise ReportError(f"Unknown report format for {spec!r}; "
                          f"use a path ending in .json, .csv or .txt")
    return suffix[1:]


def write_reports(specs: Iterable[str], reports: Sequence[RunReport], *, batch: bool = False,
                  guard: Optional[PathGuard] = None) -> List[Path]:
    """Write *reports* to every path in *specs*; returns what was written.

    A spec holding ``{stem}``-style fields becomes one file per report (two
    reports that would share a file are refused); otherwise all reports share
    the file. With a *guard*, every path is
    confined after the fields are filled in.
    """
    written: List[Path] = []
    base = common_base(r.input for r in reports if r.input)
    plans = []
    for spec in specs:
        validate_report_spec(spec)
        grouped: Dict[str, List[RunReport]] = {}
        for index, report in enumerate(reports):
            grouped.setdefault(_expand(spec, report, index, base), []).append(report)
        if "{" in spec:
            _refuse_shared_files(spec, [r.input or r.pipeline for r in reports])
        plans.append((spec, grouped))
    for spec, grouped in plans:
        for target, group in grouped.items():
            as_list = batch and target == spec
            text = _RENDERERS[Path(target).suffix.lower()](group, as_list)
            written.append(write_atomic(target, text, guard))
    return written


def check_report_templates(specs: Iterable[str], inputs: Sequence[str]) -> None:
    """Raise ReportError when a templated report path would give two *inputs* one file.

    Run before a batch starts, so a collision costs no run time.
    """
    for spec in specs:
        if "{" in spec:
            _refuse_shared_files(spec, inputs)


def _refuse_shared_files(spec: str, inputs: Sequence[str]) -> None:
    base = common_base(inputs)
    targets = [_expand_input(spec, source, i, base) for i, source in enumerate(inputs)]
    try:
        refuse_collisions(targets, inputs, spec, "Report")
    except TemplateError as exc:
        raise ReportError(str(exc)) from None


def _expand(spec: str, report: RunReport, index: int, base: Optional[Path] = None) -> str:
    if "{" not in spec:
        return spec
    return _expand_input(spec, report.input if report.input else report.pipeline, index, base)


def _expand_input(spec: str, source: str, index: int, base: Optional[Path]) -> str:
    fields = input_fields(source, index, base)
    try:
        return render_template(spec, fields)
    except TemplateError as exc:
        raise ReportError(f"Template error in report path {spec!r}: {exc}") from None


def write_atomic(target: str, text: str, guard: Optional[PathGuard] = None) -> Path:
    """Write *text* so a reader never sees half a file: temp file, then rename."""
    path = Path(guard.resolve(target, "write", REPORT_EXTENSIONS)) if guard is not None else Path(target)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    done = False
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="") as out:
            out.write(text)
        os.replace(temp_name, path)
        done = True
    finally:
        if not done:
            Path(temp_name).unlink(missing_ok=True)
    return path


def json_value(value: Any) -> Any:
    """*value* as JSON can hold it: NaN and infinity become null, a huge integer its size."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, int) and not isinstance(value, bool):
        return int_text(value) if int_text(value).startswith("<") else value
    return value


def report_dict(report: RunReport) -> Dict[str, Any]:
    """The JSON form of one run; documented in docs/RESULTS.md."""
    def where(result) -> Optional[str]:
        return None if result.file in (None, report.pipeline) else result.file

    doc = {
        "schema": REPORT_SCHEMA,
        "pipeline": report.pipeline,
        "input": report.input,
        "verdict": report.verdict.value,
        "duration_ms": round(report.duration_ms, DURATION_DIGITS),
        "results": [{"name": m.name, "value": json_value(m.value), "unit": m.unit or None,
                     "line": m.line, "file": where(m)} for m in report.measurements],
        "checks_evaluated": report.checks_evaluated,
        "checks": [{"text": c.text, "passed": c.passed, "message": c.message,
                    "operands": [json_value(v) for v in c.operands],
                    "line": c.line, "file": where(c)} for c in report.checks],
        "error": report.error,
    }
    if report.profile is not None:
        doc["profile"] = profile_dict(report.profile)
    return doc


def _render_json(reports: Sequence[RunReport], as_list: bool) -> str:
    docs = [report_dict(r) for r in reports]
    body = docs if as_list else docs[0]
    return json.dumps(body, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def _csv_columns(reports: Sequence[RunReport]) -> List[str]:
    names: List[str] = []
    for report in reports:
        for m in report.measurements:
            if m.name not in names:
                names.append(m.name)
    return names


def csv_text(text: str) -> str:
    """*text* made safe to open in a spreadsheet: one that starts like a formula gets a leading quote."""
    return "'" + text if text.startswith(CSV_FORMULA_STARTS) else text


def csv_cell(value: Any) -> str:
    """The text of a value in a CSV report: bools as true/false, NaN empty, huge integers by size.

    Only text is escaped; a number is written as a number, so `-5` stays one.
    """
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float) and math.isnan(value):
        return ""
    if isinstance(value, int):
        return int_text(value)
    if isinstance(value, float):
        return str(value)
    return csv_text(str(value))


def _csv_header(name: str) -> str:
    return f"measure_{name}" if name in CSV_FIXED_COLUMNS else name


def _render_csv(reports: Sequence[RunReport], as_list: bool) -> str:
    names = _csv_columns(reports)
    out = io.StringIO()
    # CRLF (RFC 4180): with a bare "\n" older Pythons leave a lone CR in a cell unquoted
    writer = csv.writer(out, lineterminator="\r\n")
    writer.writerow(["input", "verdict", "checks_evaluated", *map(_csv_header, names),
                     "failed_checks", "error"])
    for report in reports:
        last = {m.name: m.value for m in report.measurements}
        failed = csv_text(FAILED_CHECK_SEPARATOR.join(
            c.message or c.text for c in report.failed_checks))
        error = csv_text((report.error or "").splitlines()[0]) if report.error else ""
        writer.writerow([csv_text(report.input or ""), report.verdict.value, report.checks_evaluated,
                         *(csv_cell(last[n]) if n in last else "" for n in names),
                         failed, error])
    return out.getvalue()


def _render_text(reports: Sequence[RunReport], as_list: bool) -> str:
    blocks = []
    for report in reports:
        head = f"Input: {escape_name(report.input)}\n" if report.input else ""
        error = f"  Error: {escape_controls(report.error)}\n" if report.error else ""
        profile = f"\nProfile\n{format_table(report.profile)}" if report.profile is not None else ""
        blocks.append(head + format_summary(report) + error + profile)
    return "\n".join(blocks)


_RENDERERS = {".json": _render_json, ".csv": _render_csv, ".txt": _render_text}
REPORT_EXTENSIONS = tuple(_RENDERERS)
