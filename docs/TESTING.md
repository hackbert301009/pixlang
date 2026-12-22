# Testing an inspection pipeline

`pixlang test` runs a pipeline over a folder of labelled images and tells you
whether it still accepts the good parts and rejects the bad ones. Run it in CI
the way you run unit tests: a change to a threshold, a PixLang upgrade or a new
OpenCV build that flips a verdict fails the build instead of reaching the line.

```
pixlang test PIPELINE --dataset DIR [--allow-no-checks] [--expect FILE] [--repeat N] [--follow-symlinks]
                      [--golden DIR] [--update-golden] [--max-diff N] [--max-changed-pct P] [--artifacts DIR]
                      [--max-failures N] [--progress {auto,always,never}] [--quiet]
                      [--verbose] [--no-plugins] [--trust-plugins] [--var KEY=VALUE] [--no-preflight]
                      [--report FILE] [--input-var NAME]
```

## Dataset

```
parts/
  pass/   a.png  b.jpg  ...    must PASS
  fail/   x.png  y.png  ...    must be rejected (FAIL)
```

The folder is the label. Both folders must exist (one may be empty); files
that are not images OpenCV reads are ignored. Every image runs the whole
pipeline with its absolute path in the variable `input` (`--input-var` renames
it), so the pipeline starts with `LOAD $input`:

```
LOAD $input
BLUR 3
THRESHOLD_OTSU
BLOBS 200
ASSERT $blobs_n == 1 "expected one part, found $blobs_n"
MEASURE width_px (blobs[0, 2]) px
CHECK 58 <= $width_px <= 62 "width $width_px px is out of tolerance"
```

`pixlang lint` counts the same variable (`input`, or the `--input-var` name) as
defined, so `pixlang lint check_bar.pxl` does not report PX005 for `$input`.
`pixlang run` does not set it: give the image with `--var input=bar.png`.

A symbolic link inside `pass/` or `fail/` is listed, labelled and matched by
`--expect` and `--golden` under its own name, not its target's. A link whose
target lies outside the dataset folder is an error (exit 2) naming the file,
so a planted link cannot pull arbitrary files into a run; pass
`--follow-symlinks` to accept such links. File names must be valid UTF-8.
`--repeat N` keeps the first run's final image and a hash of the others, so
memory does not grow with N.

Every image gets a fresh executor: no variable, buffer or result survives from
one image to the next. `--var` and `pixlang.toml` variables apply to all of
them. Plugins follow the rules of `run`: a local `<pipeline>.plugins.py` or a
plugin in `~/.pixlang/plugins` loads only with `--trust-plugins` (or
`[plugins] trust_local = true`).

```
$ python scripts/make_test_dataset.py parts      # synthetic bars, seeded
$ pixlang test examples/v05/dataset/check_bar.pxl --dataset parts
  ✓  PASS   pass/bar_00_w59.png  (expected PASS)
  ...
  ✓  FAIL   fail/bar_03_w72.png  (expected FAIL)

            expected PASS   expected FAIL
  got PASS  5 true accept   0 FALSE ACCEPT
  got FAIL  0 false reject  4 true reject
  error     0               0

  pass/  5 images, 5 as expected
  fail/  4 images, 4 as expected

  9 images: 9 as expected (100%), 0 false accept, 0 false reject, 0 error  —  OK
```

The counts per folder are part of the report. The timing (the five slowest
images and the total time) goes to stderr after the run, because it differs on
every run and would make reports and logs of identical runs differ; it is not
in `--report` files either. `--quiet` leaves it out (there is no `-q`).

A **false accept** (a bad part that passed) is the dangerous outcome: such
images are listed first, in red on a terminal, and the table names them. A
**false reject** costs yield; an **error** (verdict `ERROR`, for example an
unreadable image) means the pipeline did not run to the end. Every
mismatching image prints its reason: the failed checks with their messages and
operands, or the error.

### Exit codes

| Code | Meaning |
|------|---------|
| 0 | every image got its expected verdict and every other check below passed |
| 1 | at least one mismatch: false accept or reject, an image whose run evaluated no `CHECK` or `ASSERT` (`no_checks`; `--allow-no-checks` accepts it), a measurement outside its tolerance, a golden image that differs, a result that is not repeatable |
| 2 | an image ended in `ERROR`, a measurement named in `--expect` was never recorded, or the test cannot run (no dataset, missing `pass/` or `fail/`, no images, a bad expectation file, an unknown report format) |

## Progress on large datasets

While images run, progress goes to **stderr**; stdout carries only the report, so
`pixlang test ... > report.txt` and `--report` files stay byte-identical with or
without progress.

* On a terminal: one line that is rewritten for every image,
  `[ 37/120] pass/bar_03.png  ✓ 36 ✗ 1  ETA 0:12`, shortened to the width of the
  terminal and removed when the run ends.
* Where stderr is not a terminal (CI logs): plain lines, one per 10 images and one
  for every mismatch (marked `MISMATCH`), without an ETA, so the log is the same on
  every run.

`--progress auto` (default) shows the live line on a terminal and plain lines for
datasets of more than 10 images; `always` also prints plain lines for short
datasets; `never` prints nothing. `--quiet` turns progress off and lists only the
images that did not match in the console output (the totals still count all of
them). File names are shown with control characters written out (`\x1b`), so an
odd name cannot steer the terminal.

## Stopping early: `--max-failures N`

`--max-failures N` ends the run as soon as N images have not matched (any
mismatch or error counts), so a broken threshold does not cost a pass over
10 000 images. The run is then marked **incomplete**, never as a pass: the
console report ends with `INCOMPLETE: stopped after 2 mismatches, 120 of 400
images not run`, the exit code is 1 (or 2 when an image errored), and the JSON
summary has `"complete": false` and `"not_run": 120`. The images that did run
are reported as usual. A limit that is never reached changes nothing; N must be
at least 1.

## Pinning measurements: `--expect`

Verdicts say only pass or fail. To pin the numbers (a sample part must measure
15.0 mm wide give or take 0.05) pass a CSV:

```
input,measure,expected,tol
pass/part_a.png,width_mm,15.0,0.05
pass/part_b.png,width_mm,22.4,0.5%
pass/*,height_mm,8.0,0.1
fail/*.png,width_mm,17.0,1
```

* `input` is a file name or a glob (`*`, `?`, `[...]`) matched against the file
  name and against `folder/name`, so `pass/*` selects a folder.
* `tol` is absolute (`0.05`) or relative to `expected` (`2%`); empty means exact.
* Every row is checked against every image it matches, using the value the run
  recorded with `MEASURE` (the last one when a name is measured repeatedly).
* A deviation is a mismatch (exit 1) reported as
  `width_mm is 15.31, expected 15 ± 0.05 (limits 14.95 .. 15.05)`.
* A measure name the run never recorded is an error (exit 2), not a skip; so is
  an input pattern that matches no image or a malformed row.

## Golden images: `--golden`

```
pixlang test inspect.pxl --dataset parts --golden golden --artifacts out/diffs
pixlang test inspect.pxl --dataset parts --golden golden --update-golden
```

The final image of the pipeline (the image after its last statement; what
`SAVE` writes is not looked at) is compared with `golden/<folder>/<stem>.png`,
for example `golden/pass/bar_00_w60.png`. The folder is part of the path
because `pass/` and `fail/` may hold files of the same name; two inputs with
the same name in one folder are refused.

| Option | Meaning |
|--------|---------|
| `--max-diff N` | a pixel counts as changed when any channel differs by more than N (default 0) |
| `--max-changed-pct P` | percentage of changed pixels that is still accepted (default 0) |
| `--update-golden` | write the golden images instead of comparing: a missing or different file is written, an identical one is left alone, and the files written are listed |
| `--artifacts DIR` | for every failed comparison write `DIR/<folder>/<stem>.actual.png`, `.expected.png` and `.diff.png` (the per-pixel difference scaled to full brightness) so CI can upload them |

A different shape or pixel depth fails with both values in the message. A
missing golden fails and tells you to run `--update-golden`. Goldens are PNG
only (lossless); a float result cannot be stored, end the pipeline with
`CONVERT_DEPTH u8`. The comparison is skipped for an image whose run did not
finish (an `ASSERT` stopped it or it errored); its verdict is reported as
usual. Verdicts, `--expect` and `--golden` are independent and all apply in one
run.

Golden and artifact files are never written through a symbolic link: a link
at `golden/pass/a.png`, or a link as the `pass` / `fail` folder, fails that
image with a message naming the link, and nothing outside the golden or
artifacts directory is touched (the directory you name may itself be a link).
Files are written to a temporary name and renamed, so an interrupted run does
not leave half a PNG.

## Repeatability: `--repeat N`

Each image runs N times in the same process. All runs must agree on the
verdict, every `MEASURE` value (exactly) and the final image. Anything else
fails the image:

```
✗  PASS   pass/a.png  (expected PASS)
      not repeatable over 5 runs: width varied: range 59.2 .. 60.6, stdev 0.52
```

Results of image code can differ between OpenCV versions, platforms and
threads; this makes that visible before it turns into flaky verdicts. The
report keeps the standard deviation and range of every numeric measure that
varied.

## Report: `--report FILE`

`.json`, `.csv` or `.txt` by extension; repeatable. Parent directories are
created and the file is written atomically (as in [RESULTS.md](RESULTS.md)).
The text report is the console output without colour; the CSV has one row per
image (`input,expected,verdict,outcome,matched,complete,<measures...>,mismatches`,
a measure named like a fixed column becomes `measure_<name>`). `complete` is
`false` on every row when `--max-failures` stopped the run before all images
ran (as `summary.complete` in the JSON and the `INCOMPLETE` line of the text
report), `true` otherwise; a stopped run with no image run has no rows to carry it.

```json
{
  "schema": 1,
  "pipeline": "inspect.pxl",
  "dataset": "parts",
  "summary": {"images": 9, "complete": true, "not_run": 0, "passed": 8, "failed": 1, "errors": 0,
              "true_accepts": 5, "true_rejects": 3, "false_accepts": 1,
              "false_rejects": 0, "pass_rate": 0.8889},
  "images": [
    {
      "input": "fail/bar_01_w52.png",
      "expected": "FAIL",
      "verdict": "PASS",
      "outcome": "false_accept",
      "matched": false,
      "measures": {"width_px": 52.0},
      "mismatches": [{"kind": "verdict", "message": "expected FAIL but the part passed: ..."}],
      "repeat": {"runs": 3, "deterministic": true, "verdicts": ["PASS", "PASS", "PASS"],
                 "image_stable": true, "unstable": []},
      "golden": "matched"
    }
  ]
}
```

| Field | Meaning |
|-------|---------|
| `schema` | integer; incremented only when a field changes meaning or is removed |
| `pipeline`, `dataset` | as given on the command line |
| `summary.passed` | images that got their expected verdict with no other mismatch; `pass_rate` is `passed / images` (0 to 1) |
| `summary.complete`, `not_run` | `false` and the number of images skipped when `--max-failures` stopped the run; otherwise `true` and 0 |
| `summary.failed`, `errors` | images that mismatched; images that ended in an error (or an unknown `--expect` measure) |
| `images[].input` | the image's path inside the dataset, `pass/a.png`, the same on every machine |
| `images[].expected`, `verdict` | `PASS` or `FAIL`; the verdict may also be `ERROR` |
| `images[].outcome` | `true_accept`, `true_reject`, `false_accept`, `false_reject` or `error` |
| `images[].measures` | name to value of the first run (`null` for NaN or infinity) |
| `images[].mismatches[]` | `kind` (`verdict`, `error`, `measure`, `unknown_measure`, `golden`, `repeat`, `no_checks`) and `message` |
| `images[].repeat` | `null` without `--repeat`; otherwise `runs`, `deterministic`, `verdicts`, `image_stable` and `unstable[]` with `name`, `values`, `min`, `max`, `range`, `stdev` (`null` for non-numeric values) |
| `images[].golden` | `null` without `--golden`; `matched`, `created`, `updated`, `unchanged` or `failed` |

## CI

```yaml
- name: Inspection tests
  run: |
    python scripts/make_test_dataset.py parts   # or check out your labelled images
    pixlang test inspect.pxl --dataset parts --golden golden --repeat 3 \
      --report reports/inspection.json --artifacts reports/diffs
- uses: actions/upload-artifact@v4
  if: always()
  with:
    name: inspection
    path: reports/
```

A non-zero exit code fails the step; `if: always()` uploads the report and the
difference images from the failing run.

## From pytest

```python
from pixlang.testing import assert_inspection, run_dataset

def test_inspection():
    assert_inspection("inspect.pxl", "parts", repeat=3)      # report in the failure message

def test_no_false_accepts():
    result = run_dataset("inspect.pxl", "parts")
    assert result.summary["false_accepts"] == 0
```

`run_dataset(pipeline, dataset, **options)` returns a `DatasetResult` with
`ok`, `exit_code`, `images` (each with `verdict`, `outcome`, `measures`,
`mismatches`, `repeat`), `summary` and `golden_written`. It accepts the CLI
options as keywords (`variables`, `input_var`, `expect`, `golden`,
`update_golden`, `max_diff`, `max_changed_pct`, `artifacts`, `repeat`) plus
`plugin_loader` and `registry` for embedders; it raises `DatasetError` when the
test cannot be set up. `write_dataset_reports` and `format_console` produce the
files and the console text.
