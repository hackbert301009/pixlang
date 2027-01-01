# Results, checks and verdicts

An inspection pipeline answers two questions: what did we measure, and is the
part good. `MEASURE` records a named number, `CHECK` records a pass or a fail,
and the run ends with one verdict. Nothing stops at the first problem, so a
rejected part still gets its annotated image and every failure is reported.

```
LOAD_GLOB "parts/*.png"
...
MEASURE width_mm ($px * $mm_per_px) mm
CHECK 14.75 <= $width_mm <= 15.25 "width $width_mm:.3f out of tolerance"
CHECK contour_count == 7 "expected 7 parts, found $n"
SAVE_EACH "out/{stem}.png"
```

```
$ pixlang run inspection.pxl
  width_mm  16.02 mm
  ✗  14.75 <= $width_mm <= 15.25 — width 16.020 out of tolerance  [14.75, 16.02, 15.25]
  ✓  contour_count == 7
  Verdict: FAIL
```

## Statements

| Statement | Effect |
|-----------|--------|
| `MEASURE name <expr> [unit]` | records `{name, value, unit}` and sets `$name` (like `SET`). Inside a `FUNC` the variable is local to the call, exactly as with `SET`; the caller cannot read it, but the measurement is still recorded in the report |
| `CHECK <condition> ["message"]` | records pass or fail; the run continues |
| `VERDICT` | marks the end of the checks; does nothing |
| `VERDICT FAIL "reason"` | records a failed check from logic, for example inside an `IF` |
| `ASSERT <condition> ["message"]` | a precondition: a failure stops the run and counts as FAIL |

**MEASURE.** The value is a bare expression or one in parentheses, as after
`SET`. The optional unit is a bare word (`mm`) or a string (`"%"`). The value
must be a single number, bool or string; a buffer is an error (read one element
first: `$buf[0]`). Bare words in the value name image properties, as in
`ASSERT`: `MEASURE parts contour_count`. Measuring the same name again, in a
loop or from a `FUNC` called twice, records another entry; reports keep them
all, the CSV keeps the last value.

**CHECK.** The condition is the `ASSERT` grammar, chained comparisons included
(`14.75 <= $w <= 15.25`). Legacy image subjects work too (`CHECK width == 640`).
Every operand of a comparison is evaluated once, even after an earlier part of
a chain failed, so the report can show the actual value next to its limits. A
runtime error inside the condition (an undefined variable) is an error, not a
failed check. The message is interpolated as in `ASSERT` messages
(`$name`, `${name}`, `$name:.2f`, `$$`); it is recorded only when the check
fails, and is `null` otherwise.

**VERDICT FAIL.** It exists so a decision made in logic does not have to be
written as `CHECK false`, which the linter flags (PX015).

**ASSERT.** Unchanged: a failed `ASSERT` raises, stops the pipeline, prints its
message on stderr and is recorded as a failed check whose message is the
assert's message (or what was compared). Passing asserts are not recorded.

## Verdict

| Verdict | Meaning | Exit code |
|---------|---------|-----------|
| `PASS` | the run completed and no check or assert failed | 0 |
| `FAIL` | the run was an inspection and rejected the part | 1 |
| `ERROR` | the pipeline could not run to the end (syntax, link or runtime error, missing file, bad option) | 2 |

`ERROR` wins over `FAIL`: a run that did not finish proves nothing about the
part, even when a check had already failed. A pipeline without `MEASURE` or
`CHECK` is `PASS` when it completes.

`pixlang batch` (or `run` on a `LOAD_GLOB` pipeline) runs every file, never
stopping at a failure, and exits 0 only when every file passed; otherwise 2 if
any file errored, else 1. Each file gets a line and the batch a summary:

```
  ✓  PASS   [1/3] a.png
  ✗  FAIL   [2/3] b.png  → b is 5 wide
  ✓  PASS   [3/3] c.png

  3 files: 2 pass, 1 fail, 0 error
```

## Reports

```
pixlang run inspection.pxl --report out/result.json --report out/result.csv
pixlang batch inspection.pxl --report "reports/{stem}.json" --report summary.csv
```

`--report FILE` is repeatable and picks the format by extension: `.json`,
`.csv` or `.txt` (case-insensitive; anything else is refused before the
pipeline runs). Parent directories are created and the file is written
atomically (a temporary file in the same directory, then a rename), so a reader
never sees half a report. A pipeline cannot name a report path; only the
command line can.

In a batch, `{stem}`, `{name}` (the input file name without extension),
`{ext}`, `{dir}`, `{parent}` (the name of the input's directory), `{path}` (the
input's path below the common folder of the batch with separators written as
`__`, so `in/a/x.png` is `a__x.png`), `{hash}` (the first 8 hex digits of the
SHA-256 of the resolved input path), `{index}` (zero-based) and `{index1}` in
the path write one file per input. Two inputs that would be written to the same
file (`rep/{stem}.json` for `in/a/x.png` and `in/b/x.png`) are refused before
anything runs, with exit 2 and the inputs and the shared target listed; use
`{parent}`, `{path}` or `{hash}`. `SAVE_EACH` templates follow the same rules
and fields. Templates are filled in by a restricted formatter: no attribute or
index access (`{stem.__class__}`, `{x[0]}`), and a width or precision above
1000 or a result above 64 KiB is an error. Message formats (`$x:>10d` in a
`CHECK` or `ASSERT` message) have the same limits. `pixlang test` writes one file per `--report` and takes no fields. Without a field, the batch writes one file: a JSON array of
runs, one CSV with a row per input, one text file with every summary. For
`run`, the fields refer to the pipeline file.

### JSON

```json
{
  "schema": 1,
  "pipeline": "inspection.pxl",
  "input": null,
  "verdict": "PASS",
  "duration_ms": 12.3,
  "checks_evaluated": 1,
  "results": [
    {"name": "width_mm", "value": 15.01, "unit": "mm", "line": 12, "file": null}
  ],
  "checks": [
    {"text": "14.75 <= $width_mm <= 15.25", "passed": true, "message": null,
     "operands": [14.75, 15.01, 15.25], "line": 13, "file": null}
  ],
  "error": null
}
```

| Field | Meaning |
|-------|---------|
| `schema` | integer; incremented only when a field changes meaning or is removed |
| `pipeline` | the pipeline path as given on the command line |
| `input` | the batch input file; for `run` the value of the variable `input` (`--var input=part.png`, or another name with `--input-var NAME`), `null` when it is not set |
| `verdict` | `"PASS"`, `"FAIL"` or `"ERROR"` |
| `duration_ms` | wall time of the run, one decimal |
| `checks_evaluated` | how many `CHECK` and `ASSERT` statements were reached (a passed `ASSERT` is counted although it leaves no entry in `checks[]`); 0 means the PASS rests on no evidence |
| `results[]` | every `MEASURE` in execution order: `name`, `value` (number, bool or string; `null` for NaN or infinity), `unit` (`null` when none), `line` |
| `checks[]` | every `CHECK`, failed `ASSERT` and `VERDICT FAIL` in execution order: `text` (the condition as written, `VERDICT FAIL` for a forced reject), `passed`, `message` (interpolated; `null` when the check passed or has none), `operands` (the evaluated comparison operands, `[]` for a condition that is not a comparison), `line` |
| `error` | the error message of an `ERROR` run, otherwise `null` |

`file` is `null` for statements in the pipeline itself and the path of the
module for statements executed from an imported or included file; `line` is
the line in that file. In a batch without a template the document is an array
of these objects.

### Profile

`pixlang run --profile` adds a `profile` object to a JSON report and a
`Profile` block to a text report; without the flag neither contains it and the
reports are byte-for-byte what they were. The CSV report never has one. The
console prints the same data as a table after the summary.

```json
"profile": {
  "total_ms": 702.3,
  "commands": 8,
  "peak_rss_bytes": 285212672,
  "lines": [
    {"step": 1, "line": 1, "file": null, "command": "LOAD", "calls": 1, "ms": 552.7,
     "shape": [3651, 5476, 3], "dtype": "uint8", "image_bytes": 59978028,
     "peak_growth_bytes": 158588928}
  ],
  "slowest": [{"line": 1, "file": null, "command": "LOAD", "ms": 552.7}]
}
```

| Field | Meaning |
|-------|---------|
| `total_ms` | time spent inside commands, summed (less than `duration_ms`, which also covers statements, expressions and plugin loading) |
| `commands` | how many registry commands ran; a command inside a `FUNC` or a loop counts every time |
| `peak_rss_bytes` | the highest resident memory the process reached, in bytes on every platform (`getrusage` counts KiB on Linux and bytes on macOS; both are converted), `null` where the platform has no `getrusage` (Windows) |
| `lines[]` | one entry per source line that ran a command, sorted by file and line. A loop folds into its line: `calls` counts the runs, `ms` is their sum, `step` the position of the first run among all commands |
| `lines[].shape`, `dtype`, `image_bytes` | the image after the line's last call (`null` and 0 when the command left no image) |
| `lines[].peak_growth_bytes` | how far the calls pushed the process peak up; `null` where unknown |
| `slowest[]` | the three lines with the most total time |

Memory is the kernel's peak resident size, read before and after each command.
It sees everything the process allocates, OpenCV's internal buffers included,
and costs two system calls per command (about 5 µs for the whole bookkeeping). The mark never falls, so a command is
charged only for the part of its peak above everything before it: `0.0` means
"did not exceed an earlier peak", not "used nothing". tracemalloc was measured and rejected: it does not see
OpenCV's own allocations and made a loop of 40 000 small commands 4.5 times
slower, which would have distorted the times next to it.

The editor asks for the same object with `"profile": true` in the body of `POST /api/run` (the switch in the Timing tab) and
finds it under `profile` in the response; without the key the response has none. Because the editor server keeps running
between runs, `peak_growth_bytes` there only counts growth beyond every earlier run's peak, so it is usually 0; `image_bytes` is exact.

### CSV

One row per run (a batch has one row per input). Columns:
`input,verdict,checks_evaluated,<measure names...>,failed_checks,error`. The measure columns are
the union of the measure names over all rows, in the order they first appear;
a run that did not record a name leaves the cell empty. A name that equals a
fixed column is written as `measure_<name>`. `failed_checks` joins the message
(or the text when there is no message) of every failed check with `; `; `error`
holds the first line of the error message. Values are written in full
precision, bools as `true` / `false`. A text cell that starts with `=`, `+`, `-`, `@`, a tab or a carriage return
(an input name, a message, a string measurement) gets a leading `'` so that
a spreadsheet does not evaluate it; numbers are never changed.

### Text

The console summary, one block per input.

## Console summary

Every `run` ends with the same summary the text report contains: one line per
measurement (`width_mm  15.0123 mm`, six significant digits) and per check
(`✓` or `✗` with message and values), then `Verdict: PASS|FAIL|ERROR (N checks)`.
When the verdict is PASS and no `CHECK` or `ASSERT` was evaluated (none in the
program, or all of them inside branches that did not run) a second line says
`warning: no CHECK or ASSERT was evaluated — this PASS proves nothing`.
`--require-checks N` on `run` and `batch` turns a PASS with fewer than N
evaluated checks into an ERROR (exit 2, the message names both numbers); a
rejected part stays FAIL. A measurement that is NaN is printed as `NaN` with a
`!` note, written as `null` in JSON and as an empty CSV cell. A `CHECK` or `ASSERT` with a NaN among its evaluated operands
fails whatever the operator and however deep in `not` / `and` / `or` the NaN sits; an `IF`, `ELIF` or `WHILE`
with one is false. Control characters in values and messages (other than tab
and newline) are shown as `\x1b`-style text on the console, never sent to the terminal;
the JSON report keeps them. Colours
are used only on a terminal and never when `NO_COLOR` is set. Errors are
explained on stderr as before.

## Python

```python
ex = Executor(registry)
try:
    ex.run(pipeline)
except PixAssertionError:
    pass
ex.verdict      # Verdict.PASS / FAIL / ERROR
ex.results      # tuple of Measurement and Check (frozen dataclasses)
ex.report()     # RunReport: what the CLI prints and writes
```

`pixlang.executor.reports.write_reports(specs, reports, batch=..., guard=...)`
writes files; with a `PathGuard` every target is confined after the template
fields are filled in, which is how an embedder that lets a user choose paths
must call it.

## Editor

After a run, the bottom panel's **Results** tab shows the verdict (a badge with
text and icon), a table of measurements and the checks with their messages and
values; clicking a row jumps to its line. The same data is in the `/api/run`
response and the debugger's final payload as `verdict`, `results` and `checks`
(file names relative to the workspace).
