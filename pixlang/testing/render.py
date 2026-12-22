"""The console view and the report files (JSON, CSV, text) of a dataset run."""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from pixlang._style import Style
from pixlang.display import escape_name
from pixlang.executor.reports import (
    FAILED_CHECK_SEPARATOR,
    REPORT_SCHEMA,
    ReportError,
    csv_cell,
    csv_text,
    json_value,
    plain_style,
    validate_report_spec,
    write_atomic,
)
from pixlang.executor.results import Verdict
from pixlang.testing.results import DatasetResult, ImageResult, Instability, Outcome

CSV_FIXED_COLUMNS = ("input", "expected", "verdict", "outcome", "matched", "complete", "mismatches")
PERCENT = 100
RATE_DIGITS = 1
SLOWEST_SHOWN = 5

_OUTCOME_LABEL = {
    Outcome.TRUE_ACCEPT: "true accept",
    Outcome.TRUE_REJECT: "true reject",
    Outcome.FALSE_ACCEPT: "FALSE ACCEPT",
    Outcome.FALSE_REJECT: "false reject",
    Outcome.ERROR: "error",
}


def format_console(result: DatasetResult, style: Optional[Style] = None, *,
                   quiet: bool = False) -> str:
    """False accepts first, then every other image in dataset order, then the totals.

    *quiet* leaves out the images that matched; the totals still count them.
    """
    style = style if style is not None else plain_style()
    dangerous = [i for i in result.images if i.outcome is Outcome.FALSE_ACCEPT]
    ordered = dangerous + [i for i in result.images if i.outcome is not Outcome.FALSE_ACCEPT]
    lines: List[str] = []
    for image in ordered:
        if quiet and image.matched:
            continue
        lines.extend(_image_lines(image, style))
    for path in result.golden_written:
        lines.append(f"  {style.paint('wrote', 'cyan')}  golden {escape_name(path)}")
    lines.append("")
    lines.extend(_confusion_table(result, style))
    lines.append("")
    lines.extend(_folder_lines(result))
    lines.append("")
    lines.append(_summary_line(result, style))
    if not result.complete:
        lines.append(_incomplete_line(result, style))
    return "\n".join(lines) + "\n"


def _image_lines(image: ImageResult, style: Style) -> List[str]:
    colour = ("green" if image.matched else
              "red" if image.outcome is Outcome.FALSE_ACCEPT else
              "yellow" if image.errored else "red")
    mark = style.paint("✓" if image.matched else "✗", colour)
    head = (f"  {mark}  {image.verdict.value:<5}  {escape_name(image.sample.label)}"
            f"  (expected {image.sample.expected.value})")
    if image.outcome is Outcome.FALSE_ACCEPT:
        head = style.paint(head + "  FALSE ACCEPT", "red", "bold")
    lines = [head]
    for mismatch in image.mismatches:
        lines.append(f"        {escape_name(mismatch.message)}")
    return lines


def _confusion_table(result: DatasetResult, style: Style) -> List[str]:
    count = result.count
    errors_pass = sum(i.outcome is Outcome.ERROR and i.sample.expected is Verdict.PASS
                      for i in result.images)
    errors_fail = count(Outcome.ERROR) - errors_pass
    rows = [
        ("", "expected PASS", "expected FAIL"),
        ("got PASS", f"{count(Outcome.TRUE_ACCEPT)} true accept",
         f"{count(Outcome.FALSE_ACCEPT)} FALSE ACCEPT"),
        ("got FAIL", f"{count(Outcome.FALSE_REJECT)} false reject",
         f"{count(Outcome.TRUE_REJECT)} true reject"),
        ("error", str(errors_pass), str(errors_fail)),
    ]
    width = [max(len(row[c]) for row in rows) for c in range(3)]
    lines = ["  " + "  ".join(cell.ljust(width[c]) for c, cell in enumerate(row)).rstrip()
             for row in rows]
    if count(Outcome.FALSE_ACCEPT):
        lines[1] = lines[1].replace("FALSE ACCEPT", style.paint("FALSE ACCEPT", "red", "bold"))
    return lines


def _folder_lines(result: DatasetResult) -> List[str]:
    folders = list(dict.fromkeys(i.sample.folder for i in result.images))
    lines = []
    for folder in folders:
        images = [i for i in result.images if i.sample.folder == folder]
        matched = sum(i.matched for i in images)
        line = f"  {escape_name(folder)}/  {len(images)} images, {matched} as expected"
        if matched < len(images):
            line += f", {len(images) - matched} mismatched"
        lines.append(line)
    return lines


def format_timing(result: DatasetResult) -> str:
    """The slowest images and the total time; kept apart from the report because it differs on every run."""
    slowest = sorted(result.images, key=lambda i: -i.seconds)[:SLOWEST_SHOWN]
    lines = [f"  slowest {len(slowest)} images"]
    lines.extend(f"    {i.seconds:.2f} s  {escape_name(i.sample.label)}" for i in slowest)
    lines.append(f"  total time {result.seconds:.2f} s")
    return "\n".join(lines) + "\n"


def _summary_line(result: DatasetResult, style: Style) -> str:
    s = result.summary
    rate = round(s["pass_rate"] * PERCENT, RATE_DIGITS)
    verdict = style.paint("OK", "green", "bold") if result.ok else style.paint("FAILED", "red", "bold")
    # a right verdict with a golden or measurement mismatch is neither "as expected" nor a wrong verdict
    right = sum(i.outcome in (Outcome.TRUE_ACCEPT, Outcome.TRUE_REJECT) and not i.matched
                for i in result.images)
    other = f"{right} right verdict but another mismatch, " if right else ""
    return (f"  {s['images']} images: {s['passed']} as expected ({rate:g}%), {other}"
            f"{s['false_accepts']} false accept, {s['false_rejects']} false reject, "
            f"{s['errors']} error  —  {verdict}")


def _incomplete_line(result: DatasetResult, style: Style) -> str:
    total = len(result.images) + result.not_run
    limit = result.max_failures
    plural = "mismatch" if limit == 1 else "mismatches"
    return style.paint(f"  INCOMPLETE: stopped after {limit} {plural}, "
                       f"{result.not_run} of {total} images not run", "red", "bold")


def result_dict(result: DatasetResult) -> Dict[str, Any]:
    return {
        "schema": REPORT_SCHEMA,
        "pipeline": result.pipeline,
        "dataset": result.dataset,
        "summary": result.summary,
        "images": [_image_dict(i) for i in result.images],
    }


def _image_dict(image: ImageResult) -> Dict[str, Any]:
    return {
        "input": image.sample.label,
        "expected": image.sample.expected.value,
        "verdict": image.verdict.value,
        "outcome": image.outcome.value,
        "matched": image.matched,
        "measures": {k: json_value(v) for k, v in image.measures.items()},
        "mismatches": [{"kind": m.kind, "message": m.message} for m in image.mismatches],
        "repeat": None if image.repeat is None else {
            "runs": image.repeat.runs,
            "deterministic": image.repeat.deterministic,
            "verdicts": [v.value for v in image.repeat.verdicts],
            "image_stable": image.repeat.image_stable,
            "unstable": [_instability_dict(u) for u in image.repeat.unstable],
        },
        "golden": image.golden,
    }


def _instability_dict(item: Instability) -> Dict[str, Any]:
    return {
        "name": item.name,
        "values": [json_value(v) for v in item.values],
        "min": item.minimum,
        "max": item.maximum,
        "range": None if item.minimum is None else item.maximum - item.minimum,
        "stdev": item.stdev,
    }


def _render_json(result: DatasetResult) -> str:
    return json.dumps(result_dict(result), indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def _render_csv(result: DatasetResult) -> str:
    names: List[str] = []
    for image in result.images:
        names.extend(n for n in image.measures if n not in names)
    header = [f"measure_{n}" if n in CSV_FIXED_COLUMNS else n for n in names]
    out = io.StringIO()
    # CRLF (RFC 4180): with a bare "\n" older Pythons leave a lone CR in a cell unquoted
    writer = csv.writer(out, lineterminator="\r\n")
    writer.writerow([*CSV_FIXED_COLUMNS[:-1], *header, CSV_FIXED_COLUMNS[-1]])
    for image in result.images:
        measures = image.measures
        writer.writerow([
            csv_text(image.sample.label), image.sample.expected.value, image.verdict.value,
            image.outcome.value, "true" if image.matched else "false",
            # a column, not a footer row: DictReader and spreadsheets keep the marker with the data
            "true" if result.complete else "false",
            *(csv_cell(measures[n]) if n in measures else "" for n in names),
            csv_text(FAILED_CHECK_SEPARATOR.join(m.message for m in image.mismatches)),
        ])
    return out.getvalue()


def _render_text(result: DatasetResult) -> str:
    return format_console(result)


_RENDERERS = {"json": _render_json, "csv": _render_csv, "txt": _render_text}


def write_dataset_reports(specs: List[str], result: DatasetResult) -> List[Path]:
    """Write *result* to every spec; the format follows the extension."""
    formats = [validate_report_spec(spec) for spec in specs]
    return [write_atomic(spec, _RENDERERS[fmt](result)) for spec, fmt in zip(specs, formats)]


__all__ = ["ReportError", "format_console", "format_timing", "result_dict", "validate_report_spec",
           "write_dataset_reports"]
