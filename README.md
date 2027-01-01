# PixLang

<p align="center">
  <img src="docs/logo.svg" alt="PixLang logo" width="480"/>
</p>

**A minimal, human-readable DSL for computer vision pipelines.**

[![CI](https://github.com/hackbert301009/pixlang/actions/workflows/ci.yml/badge.svg)](https://github.com/hackbert301009/pixlang/actions)
[![Python](https://img.shields.io/badge/python-3.9%2B-blue)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## What is PixLang?

PixLang is a line-based domain-specific language for describing image processing pipelines. Write readable, reproducible, versionable vision workflows — no Python boilerplate required.

```
# inspection.pxl
SET width  640
SET height 480

LOAD "part_photo.jpg"
RESIZE $width $height
ASSERT width == 640

CHECKPOINT "original"
INCLUDE "preprocess.pxl"

FIND_CONTOURS
DRAW_BOUNDING_BOXES
OVERLAY "original" 0.3

DRAW_TEXT "INSPECTION v1.2" 12 35 1.0 255 255 80 2 "duplex"
COMPARE "original"
SAVE "output/result.png"
```

---

## Features

| Category | Feature |
|---|---|
| **Language** | Expressions (`+ - * / & \| ^ << >>`), `IF/ELIF/ELSE`, `WHILE`, `FOR`, `REPEAT`, `FUNC`/`RETURN`, typed **buffers & pointers** (`ALLOC`, `&buf[..]`, `*p`), **modules + linker** (`IMPORT`/`EXPORT`) — see [docs/LANGUAGE.md](docs/LANGUAGE.md) |
| **Editor** | Browser IDE: autocomplete, hover docs, live lint, compare slider, flow diagram, step debugger, a Results tab with the verdict, dark/light theme, phone layout |
| **Composition** | `INCLUDE` sub-pipelines with shared context |
| **Validation** | `ASSERT` runtime checks (width, height, channels, min, max, contour_count, detection_count); `MEASURE` / `CHECK` results, a PASS / FAIL / ERROR verdict, JSON / CSV reports and exit codes ([docs/RESULTS.md](docs/RESULTS.md)) |
| **Testing** | `pixlang test` runs a pipeline over a labelled `pass/` and `fail/` image folder and reports false accepts and rejects, pinned measurements, golden images and repeatability, with exit codes and reports for CI ([docs/TESTING.md](docs/TESTING.md)) |
| **Blobs** | `BLOBS` measures the connected objects of a mask into a table (area, centroid, box, angle, circularity, ...), `SORT_BLOBS`, `DRAW_BLOBS` — see [docs/LANGUAGE.md](docs/LANGUAGE.md#15-blob-analysis) |
| **Metrology** | `CALIBRATE`, sub-pixel `CALIPER`, `LINE_PROFILE`, `FIT_RECT`, `FIT_CIRCLE`, `FIND_TEMPLATE` with results in mm — see [docs/LANGUAGE.md](docs/LANGUAGE.md#16-metrology) |
| **ML inference** | `INFER` runs an ONNX detector or classifier (YOLOv8/v11, YOLOv5, NMS-exported), `FILTER_DETECTIONS`, `DRAW_DETECTIONS`, `CROP_DETECTION`, `DETECTIONS_TO_VARS`, `CLASSIFY_TO_VARS`, `ASSERT detection_count` — optional `ml` extra (`pip install -e ".[ml]"` in a checkout), see [docs/LANGUAGE.md](docs/LANGUAGE.md#17-ml-inference) |
| **ROI** | `ROI x y w h … ROI_RESET` — process masked regions, auto-paste back |
| **FRAME** | `FRAME $tpl_x $tpl_y … END` — positions inside are relative to a found feature; results stay in image coordinates — see [docs/LANGUAGE.md](docs/LANGUAGE.md#frame) |
| **Batch** | `LOAD_GLOB` + `SAVE_EACH` — multi-file runs with template filenames |
| **Plugins** | Entry-points (auto), local `.plugins.py` / directory (opt-in via `--trust-plugins`) |
| **Linter** | 22 rules, `pixlang lint`, integrated into watch mode |
| **Watch** | `pixlang watch` — file-change polling with auto-rerun, prints the results and verdict of every run |
| **Config** | `pixlang.toml` — project-level variables, defaults, lint overrides |
| **87 commands** | I/O · Geometry · Color · Threshold · Filter · Morphology · Analysis · Annotation · Composition · Metrology · ML · Depth · Bitwise · LUT · Channels · Raw/embedded |

---

## Installation

Python 3.9 to 3.13, OpenCV 4.10 or newer (4.x and 5.x are tested) and NumPy 1.24 or newer.

```bash
git clone https://github.com/hackbert301009/pixlang.git
cd pixlang
pip install -e .
pip install -e ".[editor]"  # optional: the visual editor (flask)
pip install -e ".[ml]"      # optional: ONNX model inference (INFER), needs onnxruntime

# Generate a sample image and run:
python scripts/make_sample.py
pixlang run examples/pipeline.pxl --verbose
```

PixLang is not on PyPI yet. To install without a checkout, use the repository directly; quote the
requirement, because the shell would otherwise treat `[` and `>` specially:

```bash
pip install "pixlang[editor] @ git+https://github.com/hackbert301009/pixlang.git"
```

On Windows, write paths in pipelines with forward slashes (`LOAD "C:/data/part.png"`): a single
backslash in a string is an escape (`"C:\temp\new.png"` holds a tab and a newline). See
[docs/LANGUAGE.md](docs/LANGUAGE.md#windows-paths).

---

## CLI Reference

```bash
pixlang run      pipeline.pxl [--verbose] [--no-plugins] [--trust-plugins] [--var KEY=VALUE] [--no-preflight]
                              [--profile] [--report FILE] [--input-var NAME] [--require-checks N]
pixlang batch    pipeline.pxl [--verbose] [--no-plugins] [--trust-plugins] [--var KEY=VALUE] [--no-preflight]
                              [--report FILE] [--input-var NAME] [--require-checks N]
pixlang test     pipeline.pxl --dataset DIR [--allow-no-checks] [--expect FILE] [--repeat N] [--follow-symlinks]
                              [--golden DIR] [--update-golden] [--max-diff N] [--max-changed-pct P] [--artifacts DIR]
                              [--max-failures N] [--progress {auto,always,never}] [--quiet]
                              [--verbose] [--no-plugins] [--trust-plugins] [--var KEY=VALUE] [--no-preflight]
                              [--report FILE] [--input-var NAME]
pixlang link     pipeline.pxl [--map]
pixlang lint     pipeline.pxl [--var KEY=VALUE] [--input-var NAME] [--no-plugins] [--trust-plugins]
                              [--format {text,json}]
pixlang watch    pipeline.pxl [--verbose] [--no-plugins] [--trust-plugins] [--var KEY=VALUE] [--no-preflight]
                              [--interval SEC] [--no-lint]
pixlang validate pipeline.pxl [--var KEY=VALUE]
pixlang commands [--source SRC] [--category CAT]
pixlang plugins  [pipeline.pxl] [--trust-plugins]
pixlang new      <project-name>
pixlang editor   [--port 7478] [--no-browser] [--workspace DIR] [--timeout SECONDS] [--no-plugins]
pixlang --version
```

`-v` is the short form of `--verbose`; no other option has a short form (`pixlang test -q` is an error, write
`--quiet`). `pixlang <command> --help` lists every option with its default. `pixlang new` turns the name into a
lower-case folder with spaces as `_`, and a `/` in the name makes a subfolder (`bad name/x` creates `bad_name/x/`).

---

## Language Reference

### Variables
```
SET width  640
SET height 480
SET mode   "inspect"

LOAD "image.jpg"
RESIZE $width $height   # with $ prefix
RESIZE width height     # bare name also works
```

### Line Continuation

Long argument lists can be split across multiple lines using a trailing backslash:

```
DRAW_TEXT \
    "Defect detected" \
    12 35 \
    1.0 255 80 80 2

DRAW_TEXT "Defect detected" 12 35 1.0 255 80 80 2   # identical
```

Any command can use `\` at the end of a line to continue on the next.
Indentation after `\` is ignored.

### Conditionals
```
SET threshold 128

IF threshold > 100
    THRESHOLD_OTSU
ENDIF
```

Operators: `==` `!=` `<` `>` `<=` `>=`

### Loops
```
REPEAT 3
    ERODE 3 1
    DILATE 3 1
END
# $ITER = 0-based, $ITER1 = 1-based counter inside loop
```

### Expressions, Functions & Loops (v0.5)
```
SET w ($width / 2) + 8          # arithmetic, bit ops: & | ^ ~ << >>
IF $w > 100 and $mode == "fast"
    BLUR 3
ELIF $w > 50
    BLUR 5
ELSE
    BLUR 7
ENDIF

FOR i = 0 TO 4 STEP 2
    RESIZE ($w + $i) 240        # expressions in command args need ( )
END

FUNC clamp(v, lo, hi)
    IF $v < $lo
        RETURN $lo
    ENDIF
    RETURN min($v, $hi)
ENDFUNC
```

### Buffers & Pointers (v0.5)
```
ALLOC canvas 640 480 3 u8 0     # typed memory: u8 i8 u16 i16 i32 u32 f32 f64
LOAD "photo.png"
BUF orig                        # keep a copy of the current image
SET px orig[12, 40, 2]          # PEEK a pixel
SET orig[12, 40, 2] 255         # POKE a pixel
SET p &orig[10:110, 20:220]     # pointer = live view into the buffer
WITH *p
    BLUR 5                      # works in place on the region
END
SET mask (orig & 0xF0) | (orig >> 4)   # whole-buffer bit ops, wraparound like hardware
FREE orig                       # a stale pointer now raises "use-after-free"
```

### Modules & Linker (v0.5)
```
FROM "lib/filters.pxl" IMPORT SHARPEN_TWICE, clamp
IMPORT "lib/geometry.pxl" AS geo
SHARPEN_TWICE 3
geo.FIT 640 480
```
`pixlang link main.pxl --map` resolves every import across files and reports cycles, duplicate exports, undefined symbols and unused imports with `file:line:col`.

### Pipeline Composition
```
LOAD "image.jpg"
INCLUDE "preprocess.pxl"   # runs relative to this file's directory
FIND_CONTOURS
SAVE "output.png"
```

### Validation
```
ASSERT width  == 640  "Must resize to 640 first"
ASSERT height >= 100
ASSERT channels == 3
ASSERT contour_count >= 1  "No objects detected"
```

Subjects: `width` `height` `channels` `min` `max` `contour_count` `detection_count` `ndim`

### ROI (Region of Interest)
```
ROI 0 0 320 240
    GRAYSCALE
    THRESHOLD_OTSU
    FIND_CONTOURS
    DRAW_BOUNDING_BOXES
ROI_RESET
```

### Batch Processing
```
LOAD_GLOB "frames/*.jpg"
RESIZE 640 480
GRAYSCALE
THRESHOLD_OTSU
SAVE_EACH "output/{stem}_processed.png"
```

Template vars: `{stem}` `{name}` `{ext}` `{index}` `{index1}` `{dir}` `{parent}` `{path}` `{hash}`

---

## ML Inference

`INFER` runs an ONNX model on the current image and keeps what it found in the
image's metadata; the image itself is unchanged. It needs onnxruntime, which
is not installed by default: `pip install -e ".[ml]"` in a checkout, or `pip install onnxruntime`.

A model is code, so run only models you trust (details and what is bounded in
[docs/LANGUAGE.md](docs/LANGUAGE.md#models-and-files)). onnxruntime before
1.24.1 lets a model's external-weights path leave its folder; 1.24.1 and later
reject that but need Python 3.11+, so the `ml` extra installs the patched
release there and an older, unpatched one on Python 3.9 and 3.10. Checked by
loading a model with an escaping path: 1.19.2, 1.21.1, 1.22.1 and 1.23.2 load
it, 1.24.1 and later refuse it; 1.24.0 was not tested.

```
LOAD "frame.jpg"
INFER "yolov8n.onnx" 0.30 0.45 "coco.names"   # model [conf] [iou] [labels file]
FILTER_DETECTIONS person 0.5
DRAW_DETECTIONS 2
DETECTIONS_TO_VARS                            # det_count, det_best_label, det_best_x ...
CHECK detection_count >= 1 "nothing found"
SAVE "detected.jpg"
```

YOLOv8/v11, YOLOv5 and detectors that export already-suppressed `[N, 6]` rows
are recognised from the shape of their output, and a single score vector is
treated as a classification. Detections are pixel coordinates: `RESIZE`, `CROP`
and the other commands that move pixels drop them, and a `ROI` shifts what it
finds back into the full image. No model ships with PixLang;
`python scripts/make_demo_onnx.py models/demo_detector.onnx` writes a synthetic one for
trying the commands (`examples/v05/detect.pxl`). Details and limits are in
[docs/LANGUAGE.md](docs/LANGUAGE.md#17-ml-inference).

---

## Command Summary

<details>
<summary>View all commands (run <code>pixlang commands</code> for usage)</summary>

**I/O:** `LOAD` `SAVE` `PRINT_INFO` `LOAD_GLOB` `SAVE_EACH`

**Geometry:** `RESIZE` `RESIZE_PERCENT` `CROP` `ROTATE` `FLIP` `AUTO_CROP`

**Color:** `GRAYSCALE` `INVERT` `NORMALIZE` `EQUALIZE_HIST` `HEATMAP`

**Threshold:** `THRESHOLD` `THRESHOLD_OTSU` `ADAPTIVE_THRESHOLD`

**Filters:** `BLUR` `MEDIAN_BLUR` `SHARPEN` `CANNY`

**Morphology:** `DILATE` `ERODE`

**Analysis:** `FIND_CONTOURS` `COMPARE` `HISTOGRAM_SAVE` `PIPELINE_STATS`

**Annotation:** `DRAW_BOUNDING_BOXES` `DRAW_CONTOURS` `DRAW_TEXT`

**Compositing:** `CHECKPOINT` `OVERLAY` `BLEND`

**Depth / Bitwise / LUT:** `CONVERT_DEPTH` `CONVERT_SCALE` `BITWISE_AND|OR|XOR|NOT` `SHIFT_LEFT|RIGHT` `BIT_PLANE` `MASK` `GAMMA` `POSTERIZE` `LUT` `DITHER`

**Channels:** `EXTRACT_CHANNEL` `MERGE_CHANNELS` `SWAP_RB` `DROP_ALPHA` `ADD_ALPHA` `CVT_COLOR` `IN_RANGE`

**Raw / embedded:** `SAVE_RAW` `LOAD_RAW` `EXPORT_C_ARRAY` `BYTESWAP` — e.g. `DITHER` + `EXPORT_C_ARRAY "logo.h" logo gray8` turns an image into a C header for microcontrollers

**Blobs / Metrology:** `BLOBS` `SORT_BLOBS` `DRAW_BLOBS` `CALIBRATE` `CALIBRATE_FROM` `CALIPER` `LINE_PROFILE` `FIT_RECT` `FIT_CIRCLE` `FIND_TEMPLATE`

**ML:** `INFER` `FILTER_DETECTIONS` `DRAW_DETECTIONS` `CROP_DETECTION` `DETECTIONS_TO_VARS` `CLASSIFY_TO_VARS`

**More CV:** `STATS` `CLAHE` `FILTER2D` `SOBEL` `LAPLACIAN` `MORPH` `PAD` `ROTATE90` `WARP_PERSPECTIVE` `CONNECTED_COMPONENTS` `ABSDIFF`

</details>

---

## Plugin System

Three discovery mechanisms, tried in order:

1. **Entry-points** — any installed package declaring `[project.entry-points."pixlang.commands"]`
2. **Local file** — `pipeline.plugins.py` next to the `.pxl` file
3. **Directory** — `~/.pixlang/plugins/` or `$PIXLANG_PLUGIN_DIR`

> **Security:** local and directory plugins run arbitrary Python, so they load only with
> `pixlang run x.pxl --trust-plugins` or `[plugins] trust_local = true` in `pixlang.toml`.
> Pip-installed entry-point plugins load automatically.

**Writing a plugin:**
```python
# my_plugin.py
def register(registry):
    @registry.register("MY_COMMAND", source="my-plugin")
    def cmd_my(image, param: int = 10):
        """MY_COMMAND [param] — does something."""
        from pixlang.commands.image import unwrap, wrap
        img, meta = unwrap(image)
        # ... process img ...
        result = wrap(img)
        result.update(meta)
        return result
```

Drop it in `~/.pixlang/plugins/` and run with `--trust-plugins`.

---

## Project Config (`pixlang.toml`)

```toml
[defaults]
verbose = false
plugins = true

[variables]
width  = 640
height = 480
mode   = "production"

[lint]
ignore = ["PX006"]

[link]
search_paths = ["lib"]
```

PixLang searches for `pixlang.toml` in the pipeline directory and parent directories.

---

## Linter Rules

| Code | Severity | Description |
|---|---|---|
| PX001 | ERROR | Pipeline does not start with LOAD (`LOAD_GLOB`, `USE`, `ALLOC`, `INCLUDE` and a call of a user `FUNC` are accepted too) |
| PX002 | WARNING | No SAVE — output never written |
| PX003 | WARNING | FIND_CONTOURS without a draw command |
| PX004 | ERROR / WARNING | `OVERLAY` / `BLEND` / `COMPARE` use a checkpoint that is not created yet (error); a warning when it is created on only some paths (one `IF` branch, a loop that may run zero times) |
| PX005 | ERROR / WARNING | `$variable` used before anything defines it (`SET`, `FOR`, `MEASURE`, or a command that writes it); a warning when it is set on only some paths (one `IF` branch, a loop that may run zero times or stop early) |
| PX006 | INFO | Identical consecutive commands |
| PX007 | WARNING | RESIZE after filtering step |
| PX008 | ERROR / WARNING | `REPEAT` with a negative or non-integer count (error) or a count of 0 (warning, the body never runs) |
| PX009 | INFO | Empty pipeline (PX002 is reported for it as well) |
| PX010 | INFO | THRESHOLD on an image that may still be colour |
| PX011 | ERROR | Unknown command name, or an unknown function in an expression (reported by the linker with a file, by PX011 without one) |
| PX012 | WARNING | Bare word looks like a typo of a defined variable |
| PX013 | WARNING | `SET` value is a bare image property or command name (stored as a string) |
| PX014 | WARNING | Same `MEASURE` name twice on one path (in one block, or again inside a nested block / `ROI`) |
| PX015 | WARNING | `CHECK` condition that cannot depend on the part |
| PX016 | WARNING | `CALIPER` with a `min_edges` that is or can be 0, `FIND_TEMPLATE` or `DETECTIONS_TO_VARS` results used without testing `cal_n` / `tpl_found` / `det_count` |
| PX017 | ERROR | A `name=value` argument that names no parameter, repeats a positional one, leaves a required one out, or a call has the wrong number of arguments |
| PX018 | WARNING | A bare word in a text parameter that is also a variable name (write `$name` or `"name"`) |
| PX019 | WARNING | Statement after `BREAK` / `CONTINUE` / `RETURN` (or after an `IF` whose every arm leaves) that no path reaches |
| PX020 | WARNING | `WHILE` whose condition nothing in the body can change, with no `BREAK` / `RETURN` (it runs into the iteration limit) |
| PX021 | ERROR | `CROP`, `ROI` or another axis-aligned command inside a `FRAME` rotated by a constant angle |
| PX022 | WARNING | A `FUNC` reads a global that is only `SET` after its call (a call between top-level statements; calls inside blocks are not judged) |

Rule crashes are reported as `PX000`; ignore rules with `[lint] ignore = [...]`.

---

## Architecture

```
pixlang/
├── parser/         lexer → Pratt expression parser → AST, caret diagnostics
├── linker/         object units, symbol resolution, IMPORT/INCLUDE linking
├── commands/       registry (arity, type coercion, usage) + built-in OpenCV handlers
├── executor/       linked-program runner: frames, buffers/pointers, loops, functions
├── plugins/        three-tier discovery loader
├── linter/         22-rule static analyser (plus PX000 for a crashed rule)
├── watcher/        polling file-change detector
├── batch/          LOAD_GLOB / SAVE_EACH / BatchRunner
├── testing/        pixlang test: dataset runner, golden images, reports
├── editor/         browser IDE: Flask server, step debugger, bundled front end
└── config/         pixlang.toml discovery + parser
```

---

## Visual Editor

`pixlang editor` opens a local, browser-based IDE for the current directory (the *workspace*).

```bash
pip install -e ".[editor]"       # once, from the checkout (installs flask)
pixlang editor                      # prints http://localhost:7478/#launch=<code>; open that address
pixlang editor --workspace ./proj   # confine file access to a directory
pixlang editor --timeout 60 --no-plugins
```

- **Workspace:** a pipeline run in the editor can read any file below the workspace (and the bundled examples) and run `.pxl` files and plugins from there, so start it in a project folder and open only pipelines you trust. What a run may *write* is narrower: no path with a component that starts with a dot (`.git`, `.vscode`, `.env`), and only the types the command documents (`SAVE` pictures, `SAVE_RAW` `.bin`/`.raw`, `EXPORT_C_ARRAY` `.h`/`.c`/`.txt`), never `pixlang.toml`, scripts, configuration or other `.pxl` files; a `.pxl` is saved only through the editor's own save. `pixlang run` on the command line has no such limits. It warns on stderr when the workspace is your home directory or `/`. The `/api/workspace/save` and `/load` endpoints keep one JSON file, `~/.pixlang_editor_workspace.json`, shared by every workspace and editor instance (the bundled page does not use them).
- **Editor:** syntax highlighting, autocomplete (commands with argument snippets, keywords, `$variables` including those commands write such as `$cal_n`, buffers, `FUNC` names), hover docs for commands and for every argument (type, default, unit, choices), signature help while typing a call, live lint markers and search (CodeMirror 6).
- **Running:** `Ctrl/Cmd+Enter` or *Auto* re-run. The preview supports zoom/pan, a before/after compare slider and a strip of every `CHECKPOINT`/buffer.
- **Feedback:** Problems panel (lint + runtime errors with line/col, click to jump), Output and per-command Timing.
- **Flow:** live flow diagram with nested `IF/ELIF/ELSE`, loops, `ROI`/`WITH` and `FUNC` blocks and per-step timing.
- **Debugger:** click the gutter (or `F9`) to set breakpoints — right-click for a conditional one — then press *Debug* (`Ctrl/Cmd+Shift+D`). Step with `F10` over / `F11` into / `Shift+F11` out, continue with `F8`, pause with `F6`, stop with `Shift+F5`. Step Into on a call of an imported or `INCLUDE`d `FUNC` opens that file read-only at the right line, the call stack names `file:line`, and breakpoints can be set in imported files (stored per file). A **Debug** side view shows the call stack, variables (typed, expandable), your **Watch** expressions (read-only PixLang expressions evaluated in the paused frame; they persist per file), buffers with thumbnails and the breakpoint list, while the preview, flow diagram, Output and Timing follow the current line. The editor is read-only during a session, run time is counted only while the program is actually running, and an abandoned paused session is stopped after 10 minutes.
- **Files:** open/save `.pxl` files in the workspace (`Ctrl/Cmd+S`), bundled examples (the `.pxl` files directly in `examples/`; the ones in `examples/v05/` open from the workspace), `Ctrl/Cmd+K` command palette, dark and light theme.

Relative `LOAD`/`SAVE`/`INCLUDE` paths resolve against the opened file's folder. `pixlang run` differs: file arguments such as `LOAD` and `SAVE` start in the current directory, `INCLUDE` and `LOAD_GLOB` in the pipeline's folder ([details](docs/LANGUAGE.md#where-relative-paths-point)).
The server listens on 127.0.0.1 only, but every local user can connect to that address, so the page (which carries the API token) is served only to a browser that presents the launch code in the address `pixlang editor` prints (`http://localhost:7478/#launch=...`). The code sits in the fragment, which the browser never sends in a request, so it stays out of logs and `Referer`; the page trades it once for an HttpOnly, SameSite=Strict session cookie and removes it from the address bar. Opening `http://localhost:7478/` by hand, or after a restart with the old address, shows a locked page that says so. API calls need the per-session token, foreign origins are rejected,
file access is confined to the workspace and runs time out. The address appears in your terminal and in the argument list of the browser launcher for a moment, so on a shared machine start the editor with `--no-browser` and paste the address yourself. Front-end dependencies are vendored —
to rebuild them see `pixlang/editor/static/vendor/BUILD.md`.

---

## VS Code Extension

`editors/vscode/` holds an extension for `.pxl` files: highlighting of every command and keyword, hover help with the parameter docs, completion of command names and `name=` arguments, and problems from `pixlang lint --format json`. It has no dependencies and no build step. **It is not published to the Marketplace yet**; build a `.vsix` with `npx @vscode/vsce package` as described in [editors/vscode/README.md](editors/vscode/README.md). Its command data is generated from the registry (`python scripts/gen_vscode_extension.py`), and a test fails when the committed files are stale.

## Testing

```bash
pytest                      # whole suite
pytest --cov=pixlang        # with coverage
pytest tests/test_editor.py tests/test_editor_api.py tests/test_editor_debug.py  # editor + debugger API
pytest tests/test_executor_assert.py  # one subject
```

---

## Roadmap

- [x] v0.5 — expressions, `FUNC`, `WHILE`/`FOR`, typed buffers & pointers, linker, hardware-near commands, editor redesign
- [ ] v0.5.1 — editor step debugger, blob analysis, metrology, inspection tests and ONNX model inference (`INFER`): implemented, listed under *Unreleased* in the CHANGELOG, not released yet
- [ ] v0.6 — IR/bytecode stage with `pixlang dis`
- [ ] v0.7 — compile cache for linked modules, tiling for very large images
- [ ] v1.0 — Language spec, stable API, PyPI release

---

## Contributing

Setup, style rules, and how to add commands and tests are in [CONTRIBUTING.md](CONTRIBUTING.md).

---

## License

MIT — see [LICENSE](LICENSE).
